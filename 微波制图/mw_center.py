"""Objective microwave fixes from dual-polarization swaths (distances in km)."""
from dataclasses import dataclass, replace

import numpy as np

EARTH = 6371.0088
STEP = 2.0


@dataclass(frozen=True)
class MwFix:
    center: tuple[float, float]
    overpass_utc: str | None
    sensor: str
    shift_km: float
    ring_detected: bool
    score: float
    confidence: str
    files: tuple[str, ...]


def _project(lat, lon, origin):
    p, p0 = np.radians(lat), np.radians(origin[0])
    d = np.radians(lon - origin[1])
    east = np.cos(p)*np.sin(d)
    north = np.cos(p0)*np.sin(p) - np.sin(p0)*np.cos(p)*np.cos(d)
    up = np.sin(p0)*np.sin(p) + np.cos(p0)*np.cos(p)*np.cos(d)
    length = np.hypot(east, north)
    scale = EARTH*np.arctan2(length, up)/np.maximum(length, 1e-15)
    return east*scale, north*scale


def _inverse(x, y, origin):
    p = np.radians(origin[0])
    angle = np.hypot(x, y)/EARTH
    s = np.sinc(angle/np.pi)/EARTH
    lat = np.arcsin(np.clip(np.cos(angle)*np.sin(p)+y*s*np.cos(p), -1, 1))
    lon = np.arctan2(x*s, np.cos(angle)*np.cos(p)-y*s*np.sin(p))
    return float(np.degrees(lat)), float((origin[1]+np.degrees(lon)+180) % 360-180)


def _fields(scene, origin, half):
    n = 2*half+1
    sums = np.zeros((4, n*n))
    nearest, scan_time = np.inf, None
    for horn in scene.horns.values():
        lat, lon = horn["lat"], horn["lon"]
        # Cull distant scans before doing spherical trigonometry on full orbits.
        ok = (abs(lat-origin[0]) <= half*STEP*1.5/110) & (abs(lat) <= 90)
        ok &= (lon >= -180) & (lon <= 360) & horn.get("valid", True)
        ok &= np.isfinite(horn["V"]) & np.isfinite(horn["H"])
        x, y = _project(lat[ok], lon[ok], origin)
        if "scan_utc" in horn and x.size:
            times = horn["scan_utc"][np.nonzero(ok)[0]]
            distance2 = np.where(np.isnat(times), np.inf, x*x+y*y)
            closest = distance2.argmin()
            if distance2[closest] < nearest:
                nearest = distance2[closest]
                scan_time = str(np.datetime_as_string(times[closest], unit="ms", timezone="UTC"))
        i, j = np.rint(np.array([x, y])/STEP).astype(int) + half
        keep = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        idx = j[keep]*n+i[keep]
        v, h = horn["V"][ok][keep], horn["H"][ok][keep]
        pct = 1.818*v-.818*h
        land = (pct > 268) & (v-h < 7)
        # Exclude warm land before smoothing H so the kernel cannot spread
        # a coastline step into the surrounding ocean. Keep all PCT samples.
        for row, values in zip(sums, (None, pct, np.where(land, 0, h), ~land)):
            row += np.bincount(idx, weights=values, minlength=n*n)

    # Limit observational support separately from the smoothing kernel.
    count = sums[0].reshape(n, n)
    reach = int(np.ceil(scene.instrument.sample_gap/(2*STEP)))
    support = count > 0
    for axis in (0, 1):
        padded = np.pad(support, [(reach, reach) if a == axis else (0, 0) for a in (0, 1)])
        support = np.lib.stride_tricks.sliding_window_view(padded, 2*reach+1, axis).any(-1)
    r2 = (np.arange(-half, half+1)*STEP)**2
    if support[r2[:, None]+r2 <= 80**2].mean() < .35:
        return None, scan_time
    kernel = np.exp(-.5*(np.arange(-10, 11)*STEP/7)**2)
    smooth = sums.reshape(4, n, n)
    land = (count > 0) & (smooth[3] == 0)
    for axis in (1, 2):
        smooth = np.apply_along_axis(np.convolve, axis, smooth, kernel, "same")
    # Extend the classification to interpolated cells between sparse scans.
    land |= (count == 0) & (smooth[3] < .5*smooth[0])
    fields = np.full((2, n, n), np.nan)
    np.divide(smooth[1], smooth[0], out=fields[0], where=support & (smooth[0] > 0))
    np.divide(smooth[2], smooth[3], out=fields[1], where=support & ~land & (smooth[3] > 0))
    return fields, scan_time


def _gradients(fields):
    valid = np.isfinite(fields[0])
    interior = np.lib.stride_tricks.sliding_window_view(valid, (3, 3)).all((-1, -2))
    y, x = np.nonzero(interior)
    y, x = y+1, x+1
    # Double-angle representation makes alignment invariant to gradient sign.
    weight, real, imag, gx, gy = np.zeros((5, *valid.shape))
    for channel, field in enumerate(fields):
        if channel == 1:
            # A one-cell halo keeps the H difference stencil off warm land.
            interior = np.lib.stride_tricks.sliding_window_view(np.isfinite(field), (3, 3)).all((-1, -2))
            keep = interior[y-1, x-1]
            y, x = y[keep], x[keep]
        dx = (field[y, x+1]-field[y, x-1])/(2*STEP)
        dy = (field[y+1, x]-field[y-1, x])/(2*STEP)
        mag = np.hypot(dx, dy)
        if not mag.size:
            continue
        cap = max(.1, np.percentile(mag, 95))
        w = np.minimum(mag, cap)
        scale = .5*w/np.maximum(mag**2, 1e-12)
        real[y, x] += scale*(dx**2-dy**2)
        imag[y, x] += scale*2*dx*dy
        weight[y, x] += w
        if channel == 0:
            gx[y, x], gy[y, x] = -dx, -dy
    return weight, real, imag, gx, gy


def _search(fields, lat, search):
    half = len(fields[0])//2
    # Pad so even the outer 110 km annulus never wraps to another scan row.
    pct, weight, real, imag, gx, gy = [
        np.pad(a, 12, constant_values=fill).ravel()
        for a, fill in zip((fields[0], *_gradients(fields)), (np.nan, 0, 0, 0, 0, 0))]
    stride = 2*(half+12)+1
    eye_allowed = np.pad(np.isfinite(fields[1]), 12).ravel()
    axis = np.arange(-54, 55, 3)
    u, v = np.meshgrid(axis, axis)
    radius = STEP*np.hypot(u, v)
    mask = (radius >= 15) & (radius <= 110)
    offsets = (u+v*stride)[mask]
    # Group offsets by 45-degree azimuth before doubling the gradient angle.
    azimuth = np.arctan2(v[mask], u[mask])
    octant = np.floor(azimuth/(np.pi/4)).astype(int) % 8
    order = octant.argsort()
    offsets, angle = offsets[order], 2*azimuth[order]
    starts = np.r_[0, np.bincount(octant).cumsum()[:-1]]
    # CCW inward tangent = -sin(pitch)*radial + cos(pitch)*azimuthal.
    signs = (1,) if lat >= 2 else (-1,) if lat <= -2 else (1, -1)
    normals = [(np.cos(angle+s*np.radians(20)), np.sin(angle+s*np.radians(20))) for s in signs]
    theta = np.arange(24)*np.pi/12
    cos, sin = np.cos(theta), np.sin(theta)
    radii = np.arange(8, 77, 4)[:, None]/STEP
    rays = (np.rint(radii*cos)+stride*np.rint(radii*sin)).astype(int)

    def peak(axis, x0=0, y0=0):
        x, y = np.meshgrid(axis+x0, axis+y0)
        dist = np.hypot(x, y)*STEP
        ok = dist <= search
        x, y, dist = x[ok], y[ok], dist[ok]
        centers = len(pct)//2+x+y*stride
        idx = centers[:, None]+offsets
        weights = weight[idx]
        total = weights.sum(1)
        valid = weights > 0
        coverage = np.minimum(1, valid.sum(1)/(.35*len(offsets)))
        coverage[np.logical_or.reduceat(valid, starts, axis=1).sum(1) < 5] = 0
        a, b = real[idx], imag[idx]
        spiral = np.maximum.reduce([(a*c+b*s).sum(1) for c, s in normals])/np.maximum(total, 1e-9)

        idx = centers[:, None, None]+rays
        outward = gx[idx]*cos+gy[idx]*sin
        # Compare the inner slope with the colder wall 8 km farther out.
        contrast = pct[centers, None, None]-pct[idx[:, 2:]]
        slope = outward[:, :-2]
        good = (slope > .25) & (contrast > 5)
        sectors = good.reshape(len(x), -1, 8, 3).sum(-1) >= 2
        closed = sectors.sum(-1) >= 5
        strength = np.where(good, np.minimum(slope, 4)*np.minimum(contrast/30, 1), 0)
        ring = (closed*strength.mean(-1)).max(1)
        ring[~eye_allowed[centers] | (coverage == 0)] = 0
        score = coverage*(spiral + .16*ring) - .000008*dist**2
        score[~np.isfinite(pct[centers])] = -np.inf
        best = score.argmax()
        if not np.isfinite(score[best]):
            return 0, 0, 0., False
        return x[best], y[best], float(score[best]), bool(ring[best] > 0)

    limit = int(search/STEP)//3*3
    x, y, _, _ = peak(np.arange(-limit, limit+1, 3))
    return peak(np.arange(-4, 5), x, y)


def _window_sum(grid, radius):
    # Leading zero for prefix differences. Only longitude is periodic.
    width = 2*radius+1
    padded = np.pad(grid, ((0, 0), (radius, radius)), mode="wrap")
    prefix = np.pad(padded, ((0, 0), (1, 0))).cumsum(axis=1)
    rows = prefix[:, width:] - prefix[:, :-width]
    prefix = np.pad(rows, ((radius+1, radius), (0, 0))).cumsum(axis=0)
    return prefix[width:] - prefix[:-width]


def _orbit_blocks(scene):
    # Bound temporary arrays for multi-million-pixel swaths.
    for horn in scene.horns.values():
        lat, lon = horn["lat"], horn["lon"]
        valid = np.broadcast_to(horn.get("valid", True), lat.shape)
        rows = max(1, 160000 // max(1, lat.shape[-1])) if lat.ndim > 1 else 160000
        for start in range(0, len(lat), rows):
            part = slice(start, start+rows)
            yield lat[part], lon[part], horn["V"][part], horn["H"][part], valid[part]


def _orbit_seeds(scene):
    count, ocean, signal = np.zeros((3, 180, 720))
    for lat, lon, v, h, valid in _orbit_blocks(scene):
        ok = (np.abs(lat) <= 45) & (lon >= -180) & (lon <= 360)
        ok &= valid & np.isfinite(v) & np.isfinite(h)
        if not ok.any():
            continue
        # Include the north boundary in the last cell. Shift [180,360] by one turn.
        row = np.minimum(np.floor(lat[ok]*2).astype(int)+90, 179)
        col = np.floor(lon[ok]*2).astype(int)+360
        col[col >= 720] -= 720
        idx = row*720+col
        v, h = v[ok], h[ok]
        pct = 1.818*v - .818*h
        diff = v - h
        # Open ocean: mid-lat specular (V-H>=25 & V>=245) or warm moist tropical ocean at 89/91 GHz.
        water = ((diff >= 25) & (v >= 245)) | ((diff >= 7) & (v >= 272) & (v <= 286) & (pct >= 275) & (pct <= 292))
        warm = np.where((pct < 275) & (v <= 285), .1*np.maximum(0, h-225), 0.)
        score = np.maximum(0, 250-pct) + warm
        for grid, weights in ((count, None), (ocean, water), (signal, score)):
            grid += np.bincount(idx, weights=weights, minlength=grid.size).reshape(grid.shape)

    total = _window_sum(count, 6)
    eligible = (count > 0) & (total > 0) & (_window_sum(ocean, 6) >= .15*total)
    mean = np.divide(signal, count, out=np.zeros_like(signal), where=eligible)
    # Fixed 3x3 stencil avoids cancellation from floating-point prefix sums.
    rows = mean + np.roll(mean, 1, 1) + np.roll(mean, -1, 1)
    smooth = rows.copy()
    smooth[1:] += rows[:-1]
    smooth[:-1] += rows[1:]
    smooth[~eligible] = 0
    # Break ties toward the first cell of a flat peak so a long cold ridge
    # cannot fill the shortlist with equally scored cells spaced 250 km apart.
    west, east = np.roll(smooth, 1, 1), np.roll(smooth, -1, 1)
    peaks = np.maximum(np.maximum(west, east), smooth)
    local = (smooth > west) & (smooth >= east)
    local[1:] &= smooth[1:] > peaks[:-1]
    local[:-1] &= smooth[:-1] >= peaks[1:]
    i, j = np.nonzero(local)
    order = np.argsort(-smooth[i, j])
    lat, lon = i[order]*.5-44.75, j[order]*.5-179.75
    seeds = []
    while lat.size and len(seeds) < 5:
        origin = float(lat[0]), float(lon[0])
        seeds.append(origin)
        x, y = _project(lat, lon, origin)
        keep = np.hypot(x, y) >= 250
        lat, lon = lat[keep], lon[keep]
    return seeds


def find_mw_center(scene, guess_center=None, *, search_km=100.0, overpass_utc=None, files=()) -> MwFix:
    if not np.isfinite(search_km) or search_km < 0:
        raise ValueError("search_km must be finite and nonnegative")
    if guess_center is None:
        files = tuple(map(str, files))
        fixes = (find_mw_center(scene, seed, search_km=120., overpass_utc=overpass_utc, files=files)
                 for seed in _orbit_seeds(scene))
        best = max(fixes, key=lambda fix: fix.score, default=None)
        if best is None:
            return MwFix((0., 0.), overpass_utc or scene.time_utc, scene.instrument.key,
                         0., False, 0., "low", files)
        return replace(best, ring_detected=False) if best.confidence == "low" else best
    origin = tuple(map(float, guess_center))
    fields, scan_time = _fields(scene, origin, int(np.ceil((search_km+90)/STEP)))
    x, y, score, ring = (0, 0, 0., False) if fields is None else _search(fields, origin[0], search_km)
    confidence = "high" if ring and score >= .22 else "medium" if score >= .12 else "low"
    if confidence == "low":
        x = y = 0
    shift = float(STEP*np.hypot(x, y))
    center = _inverse(x*STEP, y*STEP, origin) if shift else origin
    return MwFix(center, overpass_utc or scan_time or scene.time_utc, scene.instrument.key, shift, ring,
                 score, confidence, tuple(map(str, files)))
