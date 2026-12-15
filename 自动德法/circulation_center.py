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
    n = len(x)
    gx, gy = guess_center
    if n < 8:
        return CenterResult((gx, gy), 0., 0., "low", n, 0)

    w = np.minimum(w, 3*np.median(w))
    w /= w.sum()
    u, v = u/speed, v/speed
    angle = np.deg2rad(inflow_deg)
    c, s = np.cos(angle)*(1 if lat >= 0 else -1), np.sin(angle)
    # Inverse rotation makes the expected-direction dot product radial.
    a, b = c*v-s*u, -c*u-s*v
    diversity = 1-np.hypot(w@u, w@v)
    strong = np.clip(speed/np.median(speed), 0, 2)*w

    def search(cx, cy, span, steps):
        axis = np.linspace(-span, span, 2*steps+1)
        px, py = np.meshgrid(cx+axis, cy+axis)
        inside = (px-gx)**2+(py-gy)**2 <= search_km**2
        px, py = px[inside], py[inside]
        dx, dy = x-px[:, None], y-py[:, None]
        r2 = dx*dx+dy*dy
        inv = 1/np.sqrt(np.maximum(r2, 1.))
        alignment = (dx*a+dy*b)*inv
        # Require aligned support with meaningful weight in three quadrants.
        support = w*(alignment > .6)
        east, north = dx >= 0, dy >= 0
        quadrants = sum(((support*((east == i) & (north == j))).sum(axis=1) >= .045)
                        for i in (0, 1) for j in (0, 1))
        # Penalize a one-sided distribution of aligned winds and fast core winds.
        imbalance = np.hypot((support*u).sum(axis=1), (support*v).sum(axis=1))
        score = (alignment*w).sum(axis=1) - .08*imbalance - .15*((r2 < 144)*strong).sum(axis=1)
        k = np.argmax(score - (quadrants < 3))
        return float(px[k]), float(py[k]), float(score[k]), int(quadrants[k])

    coarse = search(gx, gy, search_km, 6)
    cx, cy, score, q = search(*coarse[:2], search_km/6, 6)
    shift = float(np.hypot(cx-gx, cy-gy))
    confidence = "low"
    if q >= 3 and diversity >= .18 and score >= .53 and shift < .98*search_km:
        confidence = "high" if q == 4 and n >= 20 and score >= .78 else "medium"
    return CenterResult((cx, cy), shift, score, confidence, n, q)
