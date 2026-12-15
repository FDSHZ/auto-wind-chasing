"""Cyclonic wind fit on a local east/north plane, independent of image inputs."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CenterResult:
    center: tuple[float, float]
    shift_km: float
    score: float
    confidence: str
    n_vectors: int
    quadrants: int


def solve_center(x_km, y_km, u_ms, v_ms, weight=1., *, lat, guess_center=(0., 0.),
                 search_km=75., inflow_deg=17.):
    """Return local (east, north) km. Latitude selects the sense of rotation."""
    if not np.isfinite(search_km) or search_km <= 0:
        raise ValueError("搜索半径必须为正数")
    arrays = np.broadcast_arrays(x_km, y_km, u_ms, v_ms, weight)
    x, y, u, v, w = (np.asarray(a, float).ravel() for a in arrays)
    speed = np.hypot(u, v)
    good = (np.isfinite(x) & np.isfinite(y) & np.isfinite(speed)
            & np.isfinite(w) & (w > 0) & (speed > 0))
    x, y, u, v, w, speed = (a[good] for a in (x, y, u, v, w, speed))
    gx, gy = guess_center
    nearby = np.hypot(x-gx, y-gy) < search_km+200
    x, y, u, v, w, speed = (a[nearby] for a in (x, y, u, v, w, speed))
    n = len(x)
    if n < 8:
        return CenterResult((gx, gy), 0., 0., "low", n, 0)

    w = np.minimum(w, 3*np.median(w))
    u, v = u/speed, v/speed
    angle = np.deg2rad(inflow_deg)
    c, s = np.cos(angle)*(1 if lat >= 0 else -1), np.sin(angle)
    # Inverse rotation makes the expected-direction dot product radial.
    a, b = c*v-s*u, -c*u-s*v
    strong = np.clip(speed/np.median(speed), 0, 2)

    def search(cx, cy, span, steps):
        axis = np.linspace(-span, span, 2*steps+1)
        px, py = np.meshgrid(cx+axis, cy+axis)
        inside = (px-gx)**2+(py-gy)**2 <= search_km**2
        px, py = px[inside], py[inside]
        dx, dy = x-px[:, None], y-py[:, None]
        r2 = dx*dx+dy*dy
        local = w*np.maximum(0., 1-r2/40000.)**3
        counts = (local > 0).sum(axis=1)
        local /= np.maximum(local.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        inv = 1/np.sqrt(np.maximum(r2, 1.))
        alignment = (dx*a+dy*b)*inv
        # A half-ring can constrain both axes. Penalize eccentricity mainly
        # when the radial lines are nearly parallel.
        support = local*np.clip((alignment-.6)/.4, 0., 1.)
        weights = support/np.maximum(support.sum(axis=1, keepdims=True), 1e-12)
        rx, ry = dx*inv, dy*inv
        xx = (weights*rx*rx).sum(axis=1)
        yy = (weights*ry*ry).sum(axis=1)
        xy = (weights*rx*ry).sum(axis=1)
        crossing = np.clip(4*(xx*yy-xy**2), 0., 1.)
        offset2 = (weights*dx).sum(axis=1)**2 + (weights*dy).sum(axis=1)**2
        eccentricity = offset2/np.maximum((weights*r2).sum(axis=1), 1.)
        # Amplify residuals in weak geometry without moving an exact focus.
        residual = 1-(alignment*local).sum(axis=1)
        score = (1-residual*(1+eccentricity*(1-crossing)**2)
                 - .15*((r2 < 144)*strong*local).sum(axis=1))
        rank = np.where(counts >= 8, score, -np.inf)
        if not np.isfinite(rank).any():
            return gx, gy, 0., 0, int((np.hypot(x-gx, y-gy) < 200).sum()), 360., 0.
        k = np.argmax(rank)
        east, north = dx[k] >= 0, dy[k] >= 0
        q = sum(support[k, (east == i) & (north == j)].sum() >= .045
                for i in (0, 1) for j in (0, 1))
        # Ignore negligible weights at the edge of the sampling disk.
        active = (weights[k] > .1/counts[k]) & (r2[k] >= 1)

        def largest_gap(xdir, ydir):
            angles = np.sort(np.degrees(np.arctan2(ydir[active], xdir[active])))
            if not angles.size:
                return 360.
            return np.diff(angles, append=angles[0]+360).max()

        # A displaced trial center must not inflate the observed wind span.
        gap = max(largest_gap(dx[k], dy[k]), largest_gap(a, b))
        diversity = min(crossing[k], 1-np.hypot(weights[k]@a, weights[k]@b))
        return float(px[k]), float(py[k]), float(score[k]), int(q), int(counts[k]), gap, diversity

    coarse = search(gx, gy, search_km, 6)
    cx, cy, score, q, n, gap, diversity = search(*coarse[:2], search_km/6, 6)
    shift = float(np.hypot(cx-gx, cy-gy))
    confidence = "low"
    if gap <= 285 and diversity >= .06 and score >= .53 and shift < .98*search_km:
        confidence = "high" if gap < 150 and diversity >= .18 and n >= 20 and score >= .78 else "medium"
    return CenterResult((cx, cy), shift, score, confidence, n, q)
