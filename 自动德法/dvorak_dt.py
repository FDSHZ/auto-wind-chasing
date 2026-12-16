"""Single-frame BD diagnostics. Arrays have north at the top and odd side length."""
import argparse
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout, ExitStack
from threading import Lock
from time import monotonic
from tempfile import TemporaryDirectory
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
from urllib.error import HTTPError
import sys
import json
import re
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hsd_inputs as hsd
import ascat_nrt
import dvorak_rules as rules
from circulation_center import solve_center

PLOTS = Path(__file__).resolve().parent / "出图"

CENTER_LABELS = {"ir_eye": "红外眼", "ascat_llcc": "ASCAT", "mw_archer": "微波",
                 "vis_cloud_motion": "低云导风", "initial_guess": "初猜"}
EARTH_KM = 6371.0088
NMI_KM = 1.852
LEVELS = ("CDG", "CMG", "W", "B", "LG", "MG", "DG", "OW", "WMG")
CUTS = np.array([-80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 9.])
GRAY = [85, 135, 255, 0, 160, 110, 60, 202, 242]
EYE = {"CMG": (30, 6.5), "W": (30, 6), "B": (30, 5.5), "LG": (24, 5),
       "MG": (24, 4.5), "DG": (18, 4.5), "OW": (18, 4)}
EMBC = {"W": (36, 5), "B": (36, 5), "LG": (30, 4.5), "MG": (30, 4),
        "DG": (24, 4)}
# Columns run from WMG to W.
EA = {"OW": (0, -.5), "DG": (0, 0, -.5), "MG": (0, 0, -.5, -.5),
      "LG": (.5, 0, 0, -.5, -.5), "B": (1, .5, 0, 0, -.5, -.5),
      "W": (1, .5, .5, 0, 0, -1, -1), "CMG": (1, .5, .5, 0, 0, -.5, -1)}
ANGLE = np.deg2rad(np.arange(360))
COS, SIN = np.cos(ANGLE), np.sin(ANGLE)
SPIRAL_PITCH = np.tan(np.deg2rad(10))
SPIRAL_STEP = np.deg2rad(3)


def local_xy(lat, lon, center_lat, center_lon):
    p, p0 = np.radians(lat), np.radians(center_lat)
    d = np.radians((np.asarray(lon)-center_lon+180) % 360 - 180)
    east = np.cos(p)*np.sin(d)
    north = np.cos(p0)*np.sin(p) - np.sin(p0)*np.cos(p)*np.cos(d)
    up = np.sin(p0)*np.sin(p) + np.cos(p0)*np.cos(p)*np.cos(d)
    length = np.hypot(east, north)
    angle = np.arctan2(length, up)
    scale = np.divide(angle, length, out=np.ones_like(angle), where=length > 1e-12)
    scale = EARTH_KM*np.where(angle < np.pi-1e-9, scale, np.nan)
    return east*scale, north*scale


def xy_to_latlon(x_km, y_km, center_lat, center_lon):
    p = np.radians(center_lat)
    a = np.hypot(x_km, y_km)/EARTH_KM
    s = np.sinc(a/np.pi)/EARTH_KM
    lat = np.arcsin(np.clip(np.cos(a)*np.sin(p)+y_km*s*np.cos(p), -1, 1))
    lon = np.arctan2(x_km*s, np.cos(a)*np.cos(p)-y_km*s*np.sin(p))
    return np.degrees(lat), (center_lon+np.degrees(lon)+180) % 360 - 180


def bd_gray(t):
    t = np.asarray(t)
    value = np.take(GRAY, np.searchsorted(CUTS, t, side="right"))
    value = np.where(t >= -30.5, 202-93*(t+30.5)/39.5, value)
    value = np.where(t >= 9, np.maximum(48, 242-194*(t-9)/21), value)
    return np.rint(np.where(np.isfinite(t), value, 32)).astype("uint8")


def rays(t, center, step, radius):
    # Half-step samples put run endpoints at multiples of dr.
    dr = step/2
    r = (np.arange(int(radius/dr))+.5)/2
    row = np.rint(center[0]-SIN[:, None]*r).astype(int)
    col = np.rint(center[1]+COS[:, None]*r).astype(int)
    valid = (row >= 0) & (row < len(t)) & (col >= 0) & (col < t.shape[1])
    a = t[row.clip(0, len(t)-1), col.clip(0, t.shape[1]-1)]
    return np.where(valid, a, np.nan), dr


def components(mask):
    """Four-connected components as horizontal runs (row, first, past last)."""
    edges = np.diff(mask, axis=1, prepend=False, append=False)
    rows, cols = np.nonzero(edges)
    runs = list(zip(rows[::2].tolist(), cols[::2].tolist(), cols[1::2].tolist()))
    parent = list(range(len(runs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    j = 0
    for i, (y, left, right) in enumerate(runs):
        while j < i and (runs[j][0] < y-1 or
                         (runs[j][0] == y-1 and runs[j][2] <= left)):
            j += 1
        k = j
        while k < i and runs[k][0] == y-1 and runs[k][1] < right:
            parent[root(k)] = root(i)
            k += 1
    groups = {}
    for i, run in enumerate(runs):
        groups.setdefault(root(i), []).append(run)
    return groups.values()


def find_eye(t, step, search=45, core=75, *, all_candidates=False):
    candidates = _eye_candidates(t, step, search, core)
    return candidates if all_candidates else next(candidates, None)


def _eye_candidates(t, step, search, core):
    mid = np.array(t.shape)//2
    half = min(int((search+42)/step), min(mid))
    y, x = mid-half
    window = t[y:y+2*half+1, x:x+2*half+1]
    enclosed = None
    cut = -53.5
    checked = set()
    ray_offsets = None
    # Reject components open to the search perimeter, including warm ocean.
    # Group OW and WMG together so isolated hot pixels do not shift the eye.
    for threshold in (-30.5, 9):
        warm = np.isfinite(window) & (window >= threshold)
        if not warm.any() or warm.all():
            continue
        regions = [runs for runs in components(warm)
                   if not any(row in (0, len(window)-1) or a == 0 or b == window.shape[1] for row, a, b in runs)]
        if not regions:
            continue
        # A closed wall must separate its warm interior from the exterior.
        # Test on the full field since the eyewall can lie beyond the search box.
        if enclosed is None:
            enclosed = np.zeros_like(t, dtype=bool)
            for region in components(~(t < cut)):
                if any(row in (0, len(t)-1) or a == 0 or b == t.shape[1] for row, a, b in region):
                    continue
                for row, a, b in region:
                    enclosed[row, a:b] = True
            enclosed = enclosed[y:y+len(window), x:x+window.shape[1]]
        candidates = []
        for runs in regions:
            if not enclosed[runs[0][0], runs[0][1]]:
                continue
            if len(runs) == 1:
                row, a, b = runs[0]
                candidates.append((window[row, a:b].max(), b-a, (y+row, x+(a+b-1)/2)))
                continue
            # Fill enclosed holes within the component's bounding box.
            top, left = runs[0][0], min(a for _, a, _ in runs)
            disk = np.zeros((runs[-1][0]-top+3, max(b for _, _, b in runs)-left+2), dtype="uint8")
            for row, a, b in runs:
                disk[row-top+1, a-left+1:b-left+1] = 1
            for row, a, b in next(iter(components(disk == 0))):
                disk[row, a:b] = 2
            dy, dx = np.nonzero(disk[1:-1, 1:-1] != 2)
            center = (y+top+dy.mean(), x+left+dx.mean())
            peak = max(window[row, a:b].max() for row, a, b in runs)
            candidates.append((peak, len(dy), center))
        for _, _, center in sorted(candidates, reverse=True):
            if center in checked or np.max(np.abs(center-mid)) > search/step:
                continue
            checked.add(center)
            if all(c == int(c) and core/step <= c < n-core/step for c, n in zip(center, t.shape)):
                if ray_offsets is None:
                    r = (np.arange(int(2*core/step))+.5)/2
                    ray_offsets = (np.rint(-SIN[:, None]*r).astype(int)*t.shape[1]
                                   + np.rint(COS[:, None]*r).astype(int))
                origin = int(center[0])*t.shape[1]+int(center[1])
                cold = t.ravel()[origin+ray_offsets] < cut
            else:
                polar, _ = rays(t, center, step, core)
                cold = polar < cut
            if not (cold[:-1] & cold[1:]).any(axis=1).all():
                continue
            if closed_run(cold) is not None:
                yield center


def closed_run(mask, floor=None, *, with_inner=False):
    """Track radial runs that overlap across adjacent azimuths, including 359→0."""
    if not mask.any(axis=1).all():
        return None
    edges = np.diff(mask.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    az, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]
    # A run through the origin can only contribute thickness beyond an
    # established eye floor. It cannot define a new eye boundary.
    independent = starts > 0
    if floor is not None:
        starts = np.where(independent, starts, floor[az])
    valid = (starts > 0) & (ends > starts)
    az, starts, ends, independent = (a[valid] for a in (az, starts, ends, independent))
    offsets = np.searchsorted(az, np.arange(361))
    if len(az) == 360 and np.all(np.diff(offsets) == 1):
        if np.any(starts >= np.roll(ends, 1)) or np.any(ends <= np.roll(starts, 1)):
            return None
        if with_inner:
            return starts, ends, starts if independent.all() else None
        return starts, ends
    # Start on the ray with fewest possible runs.
    pivot = np.argmin(np.diff(offsets))
    best = inner = None
    best_width = 0
    for seed in range(offsets[pivot], offsets[pivot+1]):
        paths = {seed: ends[seed]-starts[seed]}
        # Runs can split and rejoin even for one seed. Track the innermost
        # independent predecessor separately from the widest path.
        near = {seed: seed} if independent[seed] and inner is None and with_inner else {}
        wide_parents, near_parents = [], []
        for k in range(1, 360):
            a = (pivot+k) % 360
            links = {}
            outward = {}
            inward = {}
            for idx in range(offsets[a], offsets[a+1]):
                options = [(width, prev) for prev, width in paths.items()
                           if starts[idx] < ends[prev] and ends[idx] > starts[prev]]
                if options:
                    width, prev = max(options)
                    links[idx] = min(width, ends[idx]-starts[idx])
                    outward[idx] = prev
                    if near and independent[idx]:
                        closest = min((p for _, p in options if p in near), default=None)
                        if closest is not None:
                            inward[idx] = closest
            if not links:
                break
            wide_parents.append(outward)
            near_parents.append(inward)
            near = inward
            paths = links
        else:
            closed = [(width, idx) for idx, width in paths.items()
                      if starts[seed] < ends[idx] and ends[seed] > starts[idx]]
            if closed:
                def trace(last, parents):
                    chosen = np.empty(360, dtype=int)
                    for k in range(359, 0, -1):
                        chosen[(pivot+k) % 360] = last
                        last = parents[k-1][last]
                    chosen[pivot] = seed
                    return chosen

                width, idx = max(closed)
                if width > best_width:
                    best_width = width
                    chosen = trace(idx, wide_parents)
                    best = starts[chosen], ends[chosen]
                closest = min((i for _, i in closed if i in near), default=None)
                if closest is not None:
                    inner = starts[trace(closest, near_parents)]
    if best is None or not with_inner:
        return best
    return (*best, inner)


def diameters(inner):
    # Feret diameters, invariant to a displaced measurement origin.
    spans = np.ptp(np.outer(COS[:180], inner*COS) + np.outer(SIN[:180], inner*SIN), axis=1)
    return float(spans.max()), float(spans.min())


def eye_number(widths):
    for level, (minimum, number) in EYE.items():
        if widths.get(level, 0) >= minimum:
            return level, number
    return None, None


_WallRun = namedtuple("_WallRun", "start width chord lower_bound major")


def _wall_geometry(inner, *, max_major=80):
    major, minor = diameters(inner)
    if minor < 4 or (max_major is not None and major > max_major) or minor/major < .45:
        return None
    # Measure regularity about the centroid, independent of the search origin.
    xs, ys = inner*COS, inner*SIN
    rc = np.hypot(xs-xs.mean(), ys-ys.mean())
    mean = rc.mean()
    cv = rc.std()/mean
    spec = np.abs(np.fft.rfft(rc))/len(rc)
    lobe = np.sqrt(2*np.sum(spec[3:]**2))/mean
    if cv > .42 or (lobe > .20 and lobe > .85*cv):
        return None
    return major, minor, cv


def eye(t, step, center=None, *, require_warm=False):
    if center is None:
        center = np.array(t.shape)//2
    polar, dr = rays(t, center, step, min(t.shape)*step/2)
    runs = {}
    boundaries = {}
    floor = None
    for level in EYE:
        cut = CUTS[LEVELS.index(level)]
        run = closed_run(polar < cut, floor, with_inner=True)
        if run is None:
            continue
        start, end, inner = run
        if inner is not None:
            floor = inner
            boundaries[level] = inner
        runs[level] = start, end
    if not boundaries:
        return None

    # A small OW patch inside a failed convective wall cannot replace it.
    convective = any(level != "OW" and (end-start).min()*dr >= EYE[level][0]
                     for level, (start, end) in runs.items())
    providers = {}
    for level, (start, end) in runs.items():
        shape = _wall_geometry(start*dr, max_major=None)
        if shape is None:
            continue
        width = end-start
        i = int(width.argmin())
        chord = [i, float(start[i]*dr), float(end[i]*dr)]
        lower = np.all(end[width == width[i]] == polar.shape[1])
        providers[level] = _WallRun(start, float(width[i]*dr), chord, lower, shape[0])
    if not providers:
        return None

    # Index all continuous 4 nmi warm gaps once for every wall/run pairing.
    gap = int(np.ceil(4/dr))
    warm = np.cumsum(polar > -30.5, axis=1, dtype=int)
    warm = np.pad(warm, ((0, 0), (1, 0)))
    # At each radial endpoint, store the latest start of a complete gap.
    first = np.arange(warm.shape[1]-gap)
    latest = np.full_like(warm, -1)
    latest[:, gap:] = np.where(warm[:, gap:] - warm[:, :-gap] == gap, first, -1)
    np.maximum.accumulate(latest, axis=1, out=latest)
    bearings = np.arange(len(polar))
    extent = int(max(inner.max() for inner in boundaries.values())*dr/step)+2
    box = tuple(slice(max(0, int(c)-extent), int(c)+extent+1) for c in center)
    y, x = np.ogrid[box]
    x, y = x-center[1], center[0]-y
    az = np.rint(np.degrees(np.arctan2(y, x))).astype(int) % 360
    radius = np.hypot(x, y)*step
    best = None
    # Coldest first, so ties retain the colder ring.
    for ring, boundary in boundaries.items():
        inner = boundary*dr
        shape = _wall_geometry(inner)
        if shape is None:
            continue
        major, minor, cv = shape
        widths = dict.fromkeys(EYE, 0.)
        for level, provider in providers.items():
            if np.count_nonzero(latest[bearings, provider.start] >= boundary) >= 36:
                continue
            widths[level] = provider.width
        e_level, number = eye_number(widths)
        if number is None or (major > 56 and (number < 5 or minor/major < .60 or cv > .30)):
            continue
        # OW includes warm cavities in its thickness. Do not fall back to
        # that thickness when the enclosing convective wall was rejected.
        if (ring == "OW" and e_level != "OW") or (e_level == "OW" and convective):
            continue
        lower_bounds = [level for level in providers if widths[level] and providers[level].lower_bound]
        inside = t[box][radius < inner[az]]
        if not np.isfinite(inside).any():
            continue
        peak = float(np.nanmax(inside))
        if require_warm and peak < -30.5:
            continue
        column = int(np.searchsorted(CUTS, peak, side="right"))
        if 8-column >= len(EA[ring]):
            continue
        raw = EA[ring][8-column]
        if peak < -30.5:
            # A cloud-filled eye needs a substantial cold annulus on every bearing.
            outside = np.arange(polar.shape[1])*dr >= inner[:, None]
            breaks = outside & ~(polar <= -53.5)
            edge = np.where(breaks.any(axis=1), breaks.argmax(axis=1), polar.shape[1])*dr
            near, far = np.percentile(edge, [10, 90])
            if minor < 8 or (edge-inner).min() < 15 or near < .5*far:
                continue
        narrow = minor/major < 2/3
        adjusted = min(0, raw) if major > 45 or narrow else raw
        if narrow and number > 4.5 and adjusted >= 0:
            adjusted -= .5
        if best is None or (number+adjusted, adjusted) > (best["CF"], best["EA"]):
            best = dict(pattern="eye", E_level=e_level, E=number, widths_nmi=widths,
                        width_lower_bounds=lower_bounds,
                        ring=ring, eye_c=peak, eye_level=LEVELS[column], raw_EA=raw,
                        major_nmi=major, minor_nmi=minor, ratio=minor/major,
                        cold_start_ok=number >= 5 and major <= 45 and not narrow,
                        EA=adjusted, CF=number+adjusted)
    if best:
        best["ruler"] = dict(inner_nmi=(boundaries[best["ring"]][::5]*dr).tolist(),
                             chord_deg_nmi=providers[best["E_level"]].chord)
    return best


def edge_offset(x, y, step):
    """Nearest point on a pixel square, east/north from the fix."""
    def near(v):
        return float(np.sign(v)*max(0, abs(v)-.5)*step)
    return dict(dx_nmi=near(x), dy_nmi=near(y))


def field_edge(cy, cx, step):
    """When no breach is visible, the cropped field sets a lower bound."""
    return edge_offset(0, cy+1, step) if cy <= cx else edge_offset(cx+1, 0, step)


def embc(t, step):
    mid = np.array(t.shape)//2
    y, x = np.ogrid[:t.shape[0], :t.shape[1]]
    # Shortest distance to a non-member pixel's near edge. A straight
    # segment to the nearest such point is entirely in the CSC component.
    distance = np.hypot(np.maximum(abs(y-mid[0])-.5, 0),
                        np.maximum(abs(x-mid[1])-.5, 0))*step
    limit = (min(mid)+.5)*step
    depths = {}
    selected = cf = None
    for level, (minimum, value) in EMBC.items():
        cold = t < CUTS[LEVELS.index(level)]
        depth = float(distance[~cold].min(initial=limit)) if cold[tuple(mid)] else 0.
        depths[level] = depth
        if selected is None and depth >= minimum:
            selected, cf = level, value
    ruler = {}
    if selected:
        outside = ~(t < CUTS[LEVELS.index(selected)])
        if depths[selected] == limit:
            ruler = field_edge(*mid, step)
        else:
            row, col = np.unravel_index(np.argmax(outside & (distance == depths[selected])), t.shape)
            ruler = edge_offset(col-mid[1], mid[0]-row, step)
    return dict(pattern="embc", depths_nmi=depths, level=selected, CF=cf, ruler=ruler,
                prerequisite="需满足 12h 前 FT ≥ 3.5，未核验")

def shear(t, step):
    cy, cx = np.array(t.shape)//2
    best = dict(pattern="shear", distance_nmi=None, CF=None)
    clouds = []
    for runs in components(t < -30.5):
        area = sum(b-a for _, a, b in runs)*step**2
        if area < 350:
            continue
        peak = min(t[y, a:b].min() for y, a, b in runs)
        if peak > -41.5:
            continue
        # Each run is a rectangle with half-pixel margins.
        y, a, b = np.asarray(runs).T
        x = np.clip(cx, a, b-1)
        distances = np.hypot(np.maximum(abs(y-cy)-.5, 0), np.maximum(abs(x-cx)-.5, 0))
        d = float(distances.min()*step)
        if d == 0:
            outside = np.ones(t.shape, bool)
            for row, left, right in runs:
                outside[row, left:right] = False
            y, x = np.nonzero(outside)
            distances = np.hypot(np.maximum(abs(y-cy)-.5, 0), np.maximum(abs(x-cx)-.5, 0))
            d = -float(distances.min(initial=min(cx, cy)+.5)*step)
        if d <= 90:
            if d == -(min(cx, cy)+.5)*step:
                ruler = field_edge(cy, cx, step)
            else:
                i = distances.argmin()
                ruler = edge_offset(x[i]-cx, cy-y[i], step)
            clouds.append((d, area, peak, ruler))
    main = max((area for _, area, peak, _ in clouds if peak <= -53.5), default=0)
    for d, area, peak, ruler in sorted(clouds, key=lambda cloud: cloud[0]):
        if main >= 2500 and area < .2*main and peak > -53.5:
            continue
        if d < -20:
            cf = 3.5
        elif d <= 30:
            cf = 3.
        elif d <= 45:
            cf = 2.5
        elif d > 75 or peak > -48:
            cf = 1.
        else:
            cf = 2. if area >= 3000 and peak <= -63.5 else 1.5
        best.update(distance_nmi=d, CF=cf, ruler=ruler)
        break
    return best


def longest_arc(mask, *, with_start=False):
    """Longest circular run, measured in one-degree bins."""
    start, length = 0, 0
    if mask.all():
        length = 360
    elif mask.any():
        edges = np.flatnonzero(np.diff(np.tile(mask, 2), prepend=False, append=False))
        lengths = edges[1::2]-edges[::2]
        i = lengths.argmax()
        start, length = int(edges[2*i]), int(lengths[i])
    return (start, length) if with_start else length


def auto_bf(t, step, ruler=None):
    """Return BF and optionally attach its winning window to the pattern ruler."""
    if ruler is not None:
        ruler.pop("bf", None)
    # One sample per nmi. Require a core, 8 nmi warm gap and 5 nmi rainband
    # in that order on each ray. Adjacent sectors must share a radial window.
    radius = np.arange(1, min(151, int(min(t.shape)//2*step)+1))
    if len(radius) < 30:
        return 0.
    y, x = np.array(t.shape)//2
    p = t[y-np.rint(SIN[:, None]*radius/step).astype(int),
          x+np.rint(COS[:, None]*radius/step).astype(int)]

    def sustained(mask, width):
        last = np.maximum.accumulate(np.where(mask, -1, radius), axis=1)
        return (radius-last >= width) & (radius >= width)

    core = np.maximum.accumulate(sustained(p <= -30.5, 6) & (radius <= 80), axis=1)
    gap = sustained(p > -35, 8) & core
    if not gap.any():
        return 0.
    best = 0.
    for warm, cold, minimum in ((gap, -41.5, 165), (gap & sustained(p > -25, 12), -53.5, 120)):
        last = np.maximum.accumulate(np.where(warm, radius, -100), axis=1)
        band = sustained(p <= cold, 5) & (radius-last <= 25)
        for start in range(25, len(radius), 10):
            window = band[:, start:start+35]
            angle, arc = longest_arc(window.any(axis=1), with_start=True)
            if arc < 90:
                continue
            value = 1. if arc >= minimum else .5
            if value > best and ruler is not None:
                hits = window[np.arange(angle, angle+arc) % 360]
                ruler["bf"] = dict(window_nmi=[start+1, start+window.shape[1]],
                                   radius_nmi=float(np.median(start+1+hits.argmax(axis=1))),
                                   start_deg=angle, end_deg=angle+arc)
            best = value
            if best == 1.:
                return best
    return best


def band_number(wraps):
    for limit, number in ((1.33, 4.5), (1.03, 4.), (.78, 3.5), (.58, 3.),
                          (.38, 2.5), (.30, 2.), (.25, 1.5), (.20, 1.)):
        if wraps >= limit:
            return number


BAND_LEVELS = {-30.5: -41.5, -41.5: -53.5, -53.5: -63.5}


def band_edges(polar, step, cut=-30.5):
    """Return every relative warm-to-cold entrance and its own radial ridge."""
    finite = np.isfinite(polar)
    warm = finite & (polar > cut)
    cold = finite & (polar <= cut)
    edges = np.diff(cold, axis=1, prepend=False, append=False)
    az, bounds = np.divmod(np.flatnonzero(edges), edges.shape[1])
    az, lo, hi = az[::2], bounds[::2], bounds[1::2]
    keep = (lo > 0) & warm[az, lo-1] & ((hi-lo)*step >= 2)
    az, lo, hi = az[keep], lo[keep], hi[keep]
    # Inspect only the first 12 nmi, never borrowing a colder adjacent turn.
    bins = lo[:, None] + np.arange(int(np.ceil(12/step)))
    profile = polar[az[:, None], np.minimum(bins, hi[:, None]-1)]
    ridge = profile.min(axis=1)
    outside = warm[az, hi.clip(max=polar.shape[1]-1)]
    core_cut = BAND_LEVELS[cut]
    deep = (ridge <= core_cut-12) | (ridge <= min(-53.5, core_cut))
    decay = deep & (profile[:, -1] >= ridge+3)
    valid = outside | decay
    # Follow the inner half of thin bands, capped at 4 nmi inside broad bands.
    inner = (lo-.5)*step
    target = inner + np.minimum(4., (hi-lo)*step/2)
    return az[valid], inner[valid], target[valid], ridge[valid]


def curved_band(t, step, lat):
    """Match finite polar bands to inward spirals, measuring winding about the CSC."""
    best = dict(pattern="curved_band", wraps=0., cold_bonus=0., CF=None)
    cy, cx = np.array(t.shape)//2
    if not np.isfinite(t[cy, cx]):
        return best
    low, high = np.nanmin(t), np.nanmax(t)
    levels = [(cut, core) for cut, core in BAND_LEVELS.items() if high > cut and low <= core]
    if not levels:
        return best
    outer = min(180., min(cy, cx)*step+25)
    theta = np.arange(0, np.log(outer/6)/SPIRAL_PITCH, SPIRAL_STEP)
    radius = outer*np.exp(-SPIRAL_PITCH*theta)
    distance = np.arange(0, outer+20, step)/step
    dx, dy = (np.rint(v[::3, None]*distance).astype(int) for v in (COS, SIN))
    pad = max(0, int(np.ceil((outer+45)/step))-min(cy, cx)+1)
    field = np.pad(t.astype(float, copy=False), pad, constant_values=np.nan)
    score = 0.
    # Sample the central warm slot, preferring the CSC on ties.
    offsets = [(0, 0)] + [(round(r*COS[a]/step), round(r*SIN[a]/step))
                          for r in (4, 10, 16) for a in range(0, 360, 45)]
    poles = []
    for x, y in offsets:
        ox, oy = x*step, y*step
        delta = np.hypot(ox, oy)
        line = np.linspace(0, 1, 2*max(abs(x), abs(y))+1)
        path = field[cy+pad-np.rint(y*line).astype(int), cx+pad+np.rint(x*line).astype(int)]
        if delta > 25 or not np.isfinite(path).all():
            continue
        # Allow thin cloud only within the first 3 nmi. The pole must be warm.
        slot = min(path[-1], path[line*delta > 3].min(initial=np.inf))
        if slot > levels[-1][0]:
            polar = field[cy+pad-y-dy, cx+pad+x+dx]
            poles.append((ox, oy, delta, slot, path.min(), polar))
    # Iterate warmest first so equal scores retain the warmer boundary.
    searches = ((cut, core, ox, oy, delta, polar) for cut, core in levels
                for ox, oy, delta, slot, coolest, polar in poles
                if slot > cut and coolest > core)
    for cut, core_cut, ox, oy, delta, polar in searches:
        cold = np.isfinite(polar) & (polar <= cut)
        closed_pit = cold.any(axis=1).all() and cold.argmax(axis=1).max()*step < 20
        az, inner, target, ridge = band_edges(polar, step, cut)
        if len(az) < 24:
            continue
        # Invert the spiral: a matching radius index and azimuth determine phase.
        n = np.count_nonzero(radius > delta+5)
        tolerance = np.minimum(np.clip(.14*inner, 5., 7.), .33*inner)
        first = np.searchsorted(-radius[:n], -target-tolerance)
        stop = np.searchsorted(-radius[:n], -target+tolerance, side="right")
        # A 6° phase on a 3° grid requires equal parity for azimuth and index.
        first += (az-first) % 2
        offsets_k = np.arange(0, (stop-first).max(), 2)
        row, offset = np.nonzero(offsets_k < (stop-first)[:, None])
        k = first[row]+offsets_k[offset]
        for sign in ((1, -1) if abs(lat) < 2 else (1 if lat >= 0 else -1,)):
            # Store the radial run index so the ridge and edge stay paired.
            # Ruler phases are spaced by 6 degrees, samples by 3 degrees.
            tracks = np.full((60, n), -1, dtype=np.int32)
            tracks[((sign*az[row]-k) % 120)//2, k] = row
            phase, index = np.divmod(np.flatnonzero(tracks >= 0), n)
            if not index.size:
                continue
            starts = np.flatnonzero(np.r_[True, (np.diff(phase) != 0) | (np.diff(index) > 5)])
            ends = np.r_[starts[1:], len(index)]-1
            lengths = index[ends]-index[starts]+1
            runs = tracks[phase, index]
            samples = ridge[runs]
            cores = np.add.reduceat(samples <= core_cut, starts)
            depth = np.searchsorted([41.5, 53.5, 63.5, 69.5], -samples, side="right")
            scores = lengths + .01*np.add.reduceat(np.take([0, 3, 6, 15, 24], depth), starts)
            valid = ((ends-starts+1 >= 24) & (ends-starts+1 >= .8*lengths) &
                     (cores >= .2*lengths) & (scores > score))
            candidates = np.flatnonzero(valid)
            for i in candidates[np.argsort(-scores[candidates])]:
                a, b, p = index[starts[i]], index[ends[i]], phase[starts[i]]
                # The observed edge must contract proportionally to the model spiral,
                # averaged over four equal groups of hits to smooth convective towers.
                hits = runs[starts[i]:ends[i]+1]
                edge = inner[hits]
                model = radius[index[starts[i]:ends[i]+1]]
                bounds = np.arange(5)*len(edge)//4
                counts = np.diff(bounds)
                means = np.add.reduceat(edge, bounds[:-1])/counts
                model_means = np.add.reduceat(model, bounds[:-1])/counts
                drop = model_means[0]-model_means[-1]
                if (edge.min() <= max(delta, 5.5) or np.any(np.diff(means) > -step)
                        or means[0]-means[-1] < .55*drop
                        or (closed_pit and (b-a+1) < 120)):
                    continue
                if delta > 0:
                    hit_ang = az[hits]*SPIRAL_STEP
                    csc_r = np.hypot(ox+edge*np.cos(hit_ang), oy+edge*np.sin(hit_ang))
                    csc_means = np.add.reduceat(csc_r, bounds[:-1])/counts
                    if csc_means[0]-csc_means[-1] < .45*drop:
                        continue
                angle = theta[a:b+1] + 2*p*SPIRAL_STEP
                r = radius[a:b+1]
                winding = np.unwrap(np.arctan2(sign*oy+r*np.sin(angle), ox+r*np.cos(angle)))
                if np.any(np.diff(winding) < -1e-6) or winding[-1]-winding[0] < max(
                        np.deg2rad(72), .8*len(r)*SPIRAL_STEP)-1e-9:
                    continue
                score = scores[i]
                wraps = len(r)/120
                matched = tracks[p, a:b+1]
                white = (matched >= 0) & (ridge[matched] <= -69.5)
                cold = np.flatnonzero(np.diff(white, prepend=False, append=False))
                spans = cold[1::2]-cold[::2]
                bonus = .5 if wraps >= .4 and spans.max(initial=0) >= .4*len(r) else 0.
                ruler = dict(focus_offset_nmi=[ox, oy], rotation="CCW" if sign == 1 else "CW",
                             phase_deg=int(p)*6, outer_nmi=float(outer), start_idx=int(a), end_idx=int(b))
                if bonus:
                    j = 2*spans.argmax()
                    ruler.update(cold_start_idx=int(a+cold[j]), cold_end_idx=int(a+cold[j+1]-1))
                best.update(wraps=wraps, band_cut=cut, cold_bonus=bonus, CF=min(5., band_number(wraps)+bonus),
                            focus_offset_nmi=[ox, oy], rotation=ruler["rotation"], ruler=ruler)
                break
    return best


def grid(center, radius, step):
    axis = np.arange(-round(radius/step), round(radius/step)+1)*step*NMI_KM
    return xy_to_latlon(axis[None, :], -axis[:, None], *center)


def font(size, bold=False):
    weight = "Medium" if bold else "Light"
    for name, index in [(f"/System/Library/Fonts/STHeiti {weight}.ttc", 1),
                        ("/System/Library/Fonts/PingFang.ttc", 0), ("msyh.ttc", 0)]:
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def display_time(utc):
    return "LOCAL" if utc == "LOCAL" else rules.instant(utc).strftime("%Y-%m-%d %H:%M   UTC")


def storm_kind(report):
    if report["ccc"]:
        return "CCC"
    if report["inputs"].get("manual_dt") is not None:
        return "人工 DT"
    if report["pattern"] == "eye":
        return "眼型"
    if report["pattern"] == "embc" and report["CF"] is not None:
        return "嵌入中心型"
    if report["CF"] is not None and report["pattern"] in ("curved_band", "shear"):
        return "曲带型" if report["pattern"] == "curved_band" else "风切型"
    return "PT / MET"


def cross(draw, x, y, guess=False):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = (0, 8) if guess else (9, 19)
        line = (x+dx*a, y+dy*a, x+dx*b, y+dy*b)
        draw.line(line, (5, 22, 34, 170), 4 if guess else 5)
        draw.line(line, (180, 252, 255, 215) if guess else "#ff7042", 2 if guess else 3)


def draw_ruler(draw, report, center, scale):
    def point(x, y):
        return 450+x*scale, 450-y*scale

    def radial(deg, radius):
        angle = np.radians(deg)
        return point(radius*np.cos(angle), radius*np.sin(angle))

    def stroke(points, color, width=2):
        draw.line(points, (4, 21, 34, 160), width+2)
        draw.line(points, color, width)

    def tick(a, b, color):
        x, y = a
        dx, dy = np.subtract(b, a)
        length = max(np.hypot(dx, dy), .001)
        u, v = -6*dy/length, 6*dx/length
        stroke([(x-u, y-v), (x+u, y+v)], color)

    def measured(points, color):
        stroke(points, color, 3)
        tick(points[0], points[1], color)
        tick(points[-1], points[-2], color)

    x, y = np.asarray(local_xy(*report.get("input_center", center), *center))/NMI_KM
    distance = np.hypot(x, y)
    if np.isfinite(distance) and distance >= 2.-1e-10:
        for d in np.arange(0, min(640, distance*scale), 9):
            draw.line([point(x*f/distance/scale, y*f/distance/scale)
                       for f in (d, min(d+5, distance*scale))], (175, 248, 255, 190))
        cross(draw, *point(x, y), guess=True)

    r = report.get("ruler", {})
    mint, amber = (54, 255, 209, 220), (255, 193, 45, 230)
    if "phase_deg" in r:
        fx, fy = r["focus_offset_nmi"]
        sign = 1 if r["rotation"] == "CCW" else -1
        theta = SPIRAL_STEP*np.arange(r["start_idx"], r["end_idx"]+1)
        radius = r["outer_nmi"]*np.exp(-SPIRAL_PITCH*theta)
        angle = theta+np.deg2rad(r["phase_deg"])
        arc = list(zip(*point(fx+radius*np.cos(angle), fy+sign*radius*np.sin(angle))))
        measured(arc, mint)
        if "cold_start_idx" in r:
            stroke(arc[r["cold_start_idx"]-r["start_idx"]:r["cold_end_idx"]-r["start_idx"]+1], amber, 4)
        u, v = point(fx, fy)
        draw.ellipse((u-4, v-4, u+4, v+4), mint, "#112636")
    elif "dx_nmi" in r:
        measured([(450, 450), point(r["dx_nmi"], r["dy_nmi"])], amber)
    elif "inner_nmi" in r:
        wall = [radial(i*5, radius) for i, radius in enumerate(r["inner_nmi"])]
        stroke(wall+wall[:1], mint, 1)
        angle, a, b = r["chord_deg_nmi"]
        measured([radial(angle, a), radial(angle, b)], amber)
    if "bf" in r and report.get("BF", report.get("auto_bf", 0)) > 0:
        bf = r["bf"]
        for start in range(bf["start_deg"], bf["end_deg"], 6):
            stroke([radial(i, bf["radius_nmi"]) for i in range(start, min(start+3, bf["end_deg"])+1)],
                   (120, 216, 255, 195))


PANEL_KEYS = {"ascat_llcc": "ascat_fix", "mw_archer": "mw_fix", "vis_cloud_motion": "vis_fix"}
PCT_K = [100, 150, 180, 200, 220, 240, 260, 280, 300]
PCT_RGB = [(255, 255, 255), (238, 88, 255), (208, 12, 58), (255, 98, 28), (255, 232, 65),
           (34, 218, 144), (42, 183, 255), (43, 68, 166), (12, 20, 57)]


def pct_image(values):
    channels = [np.interp(values, PCT_K, c) for c in zip(*PCT_RGB)]
    rgb = np.stack(channels, axis=-1)
    rgb[~np.isfinite(values)] = (17, 38, 54)
    return Image.fromarray(rgb.astype("uint8"))


def draw_panel(image, label, report, panel):
    source = report["center_source"]
    info = report[PANEL_KEYS[source]]
    vis = source == "vis_cloud_motion"
    wind = source == "ascat_llcc"
    side = 800
    radius = len(panel["field"])*VIS_STEP/2 if vis else 220 if wind else 160

    def pixel(x, y):
        return 400+400*x/radius, 400-400*y/radius

    def locate(center):
        return pixel(*local_xy(*center, *panel["origin"]))

    draw = ImageDraw.Draw(image)
    draw.line((1260, 28, 1260, 1136), "#345265", 2)
    if wind:
        title = f"ASCAT   /   {info['platform']}    10 m 海面风"
        tile = Image.new("RGB", (side, side), "#0a1a29")
        colors = ["#94b8e3", "#42dcff", "#60efa7", "#ffdf61", "#ff904c", "#ff577b"]
        for i, color in enumerate(colors):
            label(1290+i*114, 941, f"≥ {10*i}", 19, color, True)
        label(1980, 941, "kt", 19)
        detail = f"最大风速 {info['max_wind_kt']:.1f} kt     × 剔除点     粉圈 降雨点"
    elif vis:
        day = info["mode"] == "day_b04"
        title = "低云导风   /   " + ("昼间 B04 反照率" if day else "夜间 B07 − B13 温差")
        field = panel["field"]
        gray = field*255 if day else (field+8)*255/12
        rgb = np.repeat(np.clip(gray, 0, 255)[..., None], 3, axis=2)
        if not day:
            mask = panel["mask"]
            rgb[mask] = rgb[mask]*.35 + np.array([6, 31, 74])*.65
        rgb[~np.isfinite(field)] = (17, 38, 54)
        tile = Image.fromarray(rgb.astype("uint8")).resize((side, side))
        label(1290, 941, "黑 → 白    " + ("0 – 100 %" if day else "−8 – +4 K    深蓝 遮蔽区"), 19)
        detail = f"{info['mode']}      有效矢量 {info['n_vectors']}      箭长对应 10 分钟位移"
    else:
        title = f"{info['sensor']}   /   89/91 GHz PCT (K)"
        tile = pct_image(panel["pct"]).resize((side, side), Image.Resampling.NEAREST)
        image.paste(pct_image(np.linspace(100, 300, 761)[None, :]).resize((761, 14)), (1300, 912))
        for k in PCT_K:
            label(1284+(k-100)*3.8, 947, str(k), 16)
        detail = "ring   " + ("检出" if info["ring_detected"] else "未检出")
    label(1280, 44, title, 30, "#64e4cd", True, 810)
    overlay = ImageDraw.Draw(tile, "RGBA")
    for km in range(-200, 201, 50):
        p, _ = pixel(km, 0)
        if 0 < p < side:
            overlay.line((p, 0, p, side), (113, 181, 212, 65))
            overlay.line((0, p, side, p), (113, 181, 212, 65))
            label(1280+p, 899, str(km), 14, "#bbced7")
    if wind:
        for x, y, u, v, weight, lat in zip(*panel["vectors"]):
            px, py = pixel(x, y)
            if not weight:
                overlay.line((px-4, py-4, px+4, py+4), "#938aa5", 2)
                overlay.line((px+4, py-4, px-4, py+4), "#938aa5", 2)
                continue
            if weight < 1:
                overlay.ellipse((px-5, py-5, px+5, py+5), outline="#ff86ed", width=2)
            color = colors[min(5, int(np.hypot(u, v)*.36/NMI_KM))]
            ascat_nrt.barb(overlay, px, py, u, v, lat >= 0, color)
    elif vis:
        for x, y, u, v in zip(*panel["vectors"]):
            a = pixel(x, y)
            b = pixel(x+.6*u, y+.6*v)
            dx, dy = np.subtract(b, a)*.35
            for color, width in (("#092739", 4), ("#69ffda", 2)):
                overlay.line([a, b], color, width)
                overlay.line([(b[0]-dx-dy*.6, b[1]-dy+dx*.6), b,
                              (b[0]-dx+dy*.6, b[1]-dy-dx*.6)], color, width)
    def mark(center, guess=False):
        x, y = locate(center)
        extent = max(abs(x-400), abs(y-400))
        if extent <= 400:
            cross(overlay, x, y, guess)
            return
        # Long advection can carry the fix beyond the fixed observation window.
        x, y = 400+(x-400)*340/extent, 400+(y-400)*340/extent
        overlay.text((x, y), "初猜在图外" if guess else "中心在图外", font=font(16),
                     anchor="mm", fill="#b4fcff" if guess else "#ff7042",
                     stroke_width=2, stroke_fill="#112636")

    mark(report["input_center"], guess=True)
    if vis:
        when = rules.instant(report["utc"])-timedelta(minutes=10)
        timing = f"中间帧  {when:%Y-%m-%d %H:%M} UTC"
        legend = "+ 初猜     橙色准星 拟合中心"
    else:
        x, y = locate(info["raw_center"])
        overlay.ellipse((x-12, y-12, x+12, y+12), outline="#ffe463", width=3)
        timing = f"过境  {display_time(info['overpass_utc'])}     Δt {info['dt_hours']:+.2f} h"
        legend = "+ 初猜     O 过境中心     橙色准星 平流后中心"
    mark(info.get("advected_center", info["raw_center"]))
    image.paste(tile, (1280, 85))
    label(1280, 988, f"±{radius:g} km     网格 50 km      {legend}", 19, "#bbced7", width=800)
    draw.rounded_rectangle((1275, 1028, 2105, 1136), 14, fill="#203d50")
    label(1295, 1061, timing, 22, "#64e4cd", True, 790)
    label(1295, 1105, f"{detail}      score {info['score']:.3f} / {info['confidence']}", 20, width=790)


def render(path, t, center, step, report):
    ink, pale, accent = "#112636", "#bbced7", "#64e4cd"
    panel = report.pop("_panel", None)
    dual = panel and report["center_source"] in PANEL_KEYS
    image = Image.new("RGB", (2140 if dual else 1280, 1150), ink)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=22, color="white", bold=False, width=1180):
        f = font(size, bold)
        while f.getlength(text) > width and size > 10:
            size -= 1
            f = font(size, bold)
        draw.text((x, y), text, font=f, fill=color, anchor="lm")

    label(40, 44, "红外增强  /  BD", 32, accent, True)
    ns, ew = ("N" if center[0] >= 0 else "S"), ("E" if center[1] >= 0 else "W")
    label(350, 45, f"{display_time(report['utc'])}     B{report['band']:02}     "
          f"{abs(center[0]):.3f}° {ns}    {abs(center[1]):.3f}° {ew}     "
          f"定心 {CENTER_LABELS[report['center_source']]}", 23, width=880)
    side = 900
    scale = side/(len(t)*step)
    tile = Image.fromarray(bd_gray(t)).convert("RGB").resize((side, side), Image.Resampling.NEAREST)
    overlay = ImageDraw.Draw(tile, "RGBA")
    for lat_line in (True, False):
        base, other = center if lat_line else center[::-1]
        sweep = np.linspace(other-15, other+15, 500)
        for tick in range(round(base)-6, round(base)+7):
            if lat_line and abs(tick) > 90:
                continue
            coords = (tick, sweep) if lat_line else (sweep, tick)
            x, y = local_xy(*coords, *center)
            u, v = 450+x*scale/NMI_KM, 450-y*scale/NMI_KM
            pts = list(zip(u, v))
            for a, b in zip(pts[::2], pts[1::2]):
                if np.hypot(a[0]-450, a[1]-450) > 22:
                    overlay.line([a, b], (90, 210, 245, 115))
            value = tick if lat_line else (tick+180) % 360-180
            suffix = ("N" if value >= 0 else "S") if lat_line else ("E" if value >= 0 else "W")
            text = f"{abs(value)}°{suffix}"
            if lat_line:
                v_left = v[np.argmin(abs(u))]
                if 28 < v_left < side-48:
                    draw.line((54, 85+v_left, 60, 85+v_left), pale)
                    draw.text((50, 85+v_left), text, font=font(15), fill=pale, anchor="rm")
            else:
                u_bottom = u[np.argmin(abs(v-side))]
                if 26 < u_bottom < side-26:
                    draw.line((60+u_bottom, 85+side, 60+u_bottom, 91+side), pale)
                    draw.text((60+u_bottom, 96+side), text, font=font(16), fill=pale, anchor="mt")
    draw_ruler(overlay, report, center, scale)
    cross(overlay, 450, 450)
    end = 20+30*scale
    overlay.rectangle((10, 835, end+15, 892), (8, 25, 38, 210))
    overlay.text((20, 841), "30 nmi", font=font(17), fill="white")
    overlay.line((20, 870, 20, 880, end, 880, end, 870), "white", 3)
    image.paste(tile, (60, 85))
    label(999, 114, "BD 色阶   /   °C", 24, accent, True)
    for i, level in enumerate(LEVELS):
        y = 193+i*91
        for j in range(65):
            gray = GRAY[i] if i < 7 else round(GRAY[i]-(93 if i == 7 else 194)*j/64)
            draw.line((999+j, y-24, 999+j, y+24), (gray,)*3)
        label(1084, y-12, level, 23, bold=True)
        bounds = ["< −80.5", "−80.5 ~ −75.5", "−75.5 ~ −69.5", "−69.5 ~ −63.5",
                  "−63.5 ~ −53.5", "−53.5 ~ −41.5", "−41.5 ~ −30.5", "−30.5 ~ +9.0", "≥ +9.0"]
        label(1084, y+16, bounds[i], 18, pale)
    draw.rounded_rectangle((35, 1028, 1245, 1136), 14, fill="#203d50")
    r = report
    bf = (f"自动 BF {r['auto_bf']:.1f}（未计入）" if "auto_bf" in r
          else "自动 BF 关闭或不适用")
    if "CI" in r:
        dt = "—" if r["DT"] is None else f"{r['DT']:.1f}"
        kind = storm_kind(r)
        line1 = (f"{kind}      DT {dt}      MET {r['MET']:.1f}      "
                 f"FT {r['FT']:.1f}      CI {r['CI']:.1f}")
        trend = ("自动 " if r.get("trend_source") == "auto" else "") + r["trend"]
        line2 = (f"1min  {r['wind_1min_kt']} kt        JMA 10min  {r['wind_jma_10min_kt']} kt"
                 f"        Koba {r['mslp_koba_hpa']} hPa"
                 f"        趋势 {trend}  /  {r['rate']}        CI  /  {r['ci_rule']}")
    elif r["pattern"] == "eye":
        line1 = (f"眼型    {r['E_level']} 最窄 {r['widths_nmi'][r['E_level']]:.1f} nmi"
                 f"     E# {r['E']:.1f}     EA {r['EA']:+.1f}     CF {r['CF']:.1f}    {bf}")
        line2 = (f"包围环 {r['ring']}     眼温 {r['eye_c']:+.1f} °C  /  {r['eye_level']}"
                 f"     眼径 {r['major_nmi']:.1f} × {r['minor_nmi']:.1f} nmi"
                 f"     轴比 {r['ratio']:.2f}     查表 EA {r['raw_EA']:+.1f}")
    elif r["pattern"] in ("curved_band", "shear"):
        dt = "—" if r["CF"] is None else f"{r['CF']:.1f}"
        if r["pattern"] == "curved_band":
            line1 = f"曲带型    主带 {r['wraps']:.2f} 圈    冷带修正 {r['cold_bonus']:+.1f}    DT {dt}"
            line2 = "10° 对数螺线拟合" if r["CF"] else "未找到合格主带"
        else:
            d = r["distance_nmi"]
            line1 = f"风切型    DT {dt}"
            line2 = ("90 nmi 内未找到合格深对流" if d is None else
                     f"中心在对流边缘{'内' if d < 0 else '外'} {abs(d):.1f} nmi")
    else:
        level = r["level"]
        line1 = "嵌入中心型    " + (f"{level}  {r['depths_nmi'][level]:.1f} nmi     CF {r['CF']:.1f}"
                                if level else "未达到嵌入门槛")
        line2 = r["prerequisite"] + "    " + bf
    label(60, 1061, line1, 25, accent, True)
    label(60, 1105, line2, 21, pale)
    if dual:
        draw_panel(image, label, report, panel)
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path)


def measured_rows(rows):
    for row in rows:
        source = row.get("center_source") or row.get("inputs", {}).get("center_source")
        if row.get("seeded") or row.get("interpolated") or source == "initial_guess":
            continue
        if not row.get("backfilled") or source == "ir_eye":
            yield row


def estimate_motion(history, now, guess_center):
    """East/north km/h at the most recent fix, or None without a baseline."""
    rows = list(measured_rows(history))
    latest = last_fix(rows, now)
    if latest is None:
        return None
    time = rules.instant(latest["utc"])
    if now-time > 36*rules.HOUR:
        return None
    previous = last_fix([r for r in rows if 1.5 <= (time-rules.instant(r["utc"]))/rules.HOUR <= 36], time)
    if previous:
        hours = (time-rules.instant(previous["utc"]))/rules.HOUR
        x, y = local_xy(*latest["center"], *previous["center"])
    else:
        hours = (now-time)/rules.HOUR
        if hours < 1.5:
            return None
        x, y = local_xy(*guess_center, *latest["center"])
    speed = np.hypot(x, y)/hours
    if not np.isfinite(speed):
        return None
    scale = 1/(hours*max(1., speed/65))
    return float(x*scale), float(y*scale)


def pass_center(center, motion, hours):
    if motion is None or not hours:
        return center
    return list(map(float, xy_to_latlon(motion[0]*hours, motion[1]*hours, *center)))


def search_windows(now, center, motion, hours):
    # Fixed-center coverage APIs: limit travel from each midpoint to 40 km.
    speed = np.hypot(*motion) if motion else 0.
    pairs = int(np.ceil(max(0., hours*speed/40-1)/2))
    half = hours/(2*pairs+1)
    for i in range(pairs+1):
        for offset in ((-2*i*half, 2*i*half) if i else (0.,)):
            yield now+offset*rules.HOUR, pass_center(center, motion, offset), half


def advect_fix(fix, now, rows, motion=None):
    when = rules.instant(fix.overpass_utc)
    dt = (now-when)/rules.HOUR
    raw = list(map(float, fix.center))
    result = dict(used=True, sensor=fix.sensor, overpass_utc=fix.overpass_utc,
                  raw_center=raw, advected_center=raw, dt_hours=dt,
                  ring_detected=fix.ring_detected, confidence=fix.confidence,
                  speed_kmh=0., anchor_utc=None)
    eligible = [r for r in measured_rows(rows)
                if 1.5 <= abs(when-rules.instant(r["utc"]))/rules.HOUR <= 36]
    anchor = last_fix(eligible, now)
    if anchor is None:
        result["motion"] = "no_history"
        if motion is not None:
            latest = last_fix(measured_rows(rows), now)
            speed = float(np.hypot(*motion))
            velocity = np.asarray(motion)*65/speed if speed > 65 else motion
            result.update(anchor_utc=latest["utc"] if latest else None, speed_kmh=min(speed, 65.),
                          motion="capped" if speed >= 65 else "history",
                          advected_center=pass_center(raw, velocity, dt))
        return result
    hours = (when-rules.instant(anchor["utc"]))/rules.HOUR
    # Express the backward displacement in the tangent plane at the satellite fix.
    x, y = local_xy(*anchor["center"], *raw)
    speed = np.hypot(x, y)/abs(hours)
    factor = -dt/hours * (65/speed if speed > 65 else 1.)
    result.update(anchor_utc=anchor["utc"], speed_kmh=float(min(speed, 65)),
                  motion="capped" if speed > 65 else "history",
                  advected_center=list(map(float, xy_to_latlon(x*factor, y*factor, *raw))))
    return result


_PPS_CACHE = {}
_PPS_LOCK = Lock()


@contextmanager
def _pps_listings(pps):
    folders = getattr(pps, "HALF_WIDTH", None)
    if (not isinstance(folders, dict) or not folders
            or not callable(getattr(pps, "listing", None))
            or not callable(getattr(pps, "pps_email", None))):
        yield
        return

    # Serialize temporary module overrides across concurrent fixes.
    with _PPS_LOCK:
        original = pps.listing
        email = pps.pps_email()
        expires, listings = _PPS_CACHE.get(email, (0, None))
        if listings is None or monotonic() >= expires:
            listings = {}
            with ThreadPoolExecutor(max_workers=min(5, len(folders))) as pool:
                jobs = {f"{folder}/": pool.submit(original, f"{folder}/") for folder in folders}
                for path, job in jobs.items():
                    try:
                        listings[path] = job.result()
                    except (OSError, HTTPException, ValueError, RuntimeError):
                        # Retry failed directories through the normal search error handling.
                        continue
            _PPS_CACHE[email] = monotonic() + 180, listings

        def listing(path):
            return listings[path].copy() if path in listings else original(path)

        pps.listing = listing
        try:
            yield
        finally:
            pps.listing = original


def microwave_fix(args, utc, panel=None):
    now = rules.instant(utc)
    rows = fix_history(args)
    motion = estimate_motion(rows, now, args.center)
    path = str(Path(__file__).resolve().parents[1] / "微波制图")
    sys.path.insert(0, path)
    try:
        import pps_nrt
        import mw_center
        with _pps_listings(pps_nrt):
            orbit = None
            for ref, center, half in search_windows(now, args.center, motion, args.mw_hours):
                if orbit and abs(ref-now)-half*rules.HOUR > abs(when-now):
                    break
                try:
                    candidate = pps_nrt.fetch_overpass(center, utc=utc if ref == now else ref.isoformat(),
                                                       window_hours=half, channel="PCT")
                except ValueError as exc:
                    if "PPS_EMAIL" in str(exc):
                        raise
                    continue
                if candidate is None:
                    continue
                time = rules.instant(candidate.overpass_utc)
                if orbit is None or abs(time-now) < abs(when-now):
                    orbit, when = candidate, time
            if orbit is None:
                return dict(used=False, reason="no_overpass")
            center = pass_center(args.center, motion, (when-now)/rules.HOUR)
            fix = mw_center.find_mw_center(orbit.scene, center, overpass_utc=orbit.overpass_utc,
                                            files=[p.name for p in orbit.paths])
    except ValueError as exc:
        return dict(used=False, reason="missing_credentials" if "PPS_EMAIL" in str(exc) else "no_overpass")
    except (OSError, HTTPException, ImportError, KeyError, EOFError, RuntimeError, OverflowError):
        # PPS/reader errors may include authentication data. Never echo them.
        return dict(used=False, reason="network_or_data_error")
    finally:
        sys.path.remove(path)
    if fix.confidence == "low":
        return dict(used=False, reason="low_confidence")
    result = advect_fix(fix, now, rows, motion)
    if hasattr(fix, "score"):
        result["score"] = float(fix.score)
    if panel is not None and hasattr(orbit.scene, "horns"):
        # Same support mask and PCT smoothing as the fix. Grid rows increase northward.
        try:
            half = round(160/mw_center.STEP)
            fields, _ = mw_center._fields(orbit.scene, fix.center, half)
        except (AttributeError, KeyError, ValueError, IndexError):
            # Missing optional display data must not discard an accepted fix.
            return result
        if fields is not None and np.isfinite(fields[0]).any():
            panel.update(origin=fix.center, pct=fields[0, ::-1].astype("float32"))
    return result


VIS_STEP = 1.6  # km
VIS_RADIUS = 150.  # Exclude peripheral steering flow beyond twice the search radius.


def solar_zenith(utc, lat, lon):
    """Approximate solar zenith using fractional year and equation of time."""
    dt = rules.instant(utc)
    hour = dt.hour + dt.minute/60 + dt.second/3600
    g = 2*np.pi/365*(dt.timetuple().tm_yday-1+(hour-12)/24)
    eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)
                 -.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec = (.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)
           +.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g))
    ha = np.radians(hour*15+lon+eq/4-180)
    p = np.radians(lat)
    cosine = np.sin(p)*np.sin(dec)+np.cos(p)*np.cos(dec)*np.cos(ha)
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def low_cloud(signal, ir, day):
    valid = np.isfinite(ir)
    # The warm tail is a local sea-surface proxy only with enough warm samples.
    minimum = -10.
    if np.count_nonzero(valid & (ir > 0)) >= max(16, .1*ir.size):
        minimum = np.clip(np.percentile(ir[valid], 90) - 22., -12., -2.)
    bad = ~valid | (ir < minimum)
    # One pixel of clearance around cold anvils and missing B13.
    mask = np.lib.stride_tricks.sliding_window_view(np.pad(bad, 1), (3, 3)).any((-1, -2))
    if not day:
        signal = signal-ir
        mask |= signal > 4.
    return np.where(mask, np.nan, signal)


def phase_motion(first, second, before, after):
    """Batched window spectra to east/north m/s and peak prominence."""
    cross = second*first.conj()
    # Soft whitening limits phase noise in weak spectral components.
    mag = np.abs(cross)
    cross /= mag + .01*mag.mean(axis=(-1, -2), keepdims=True) + 1e-15
    corr = np.fft.irfft2(cross)
    n, size, _ = corr.shape
    rows = np.arange(n)
    y, x = np.divmod(corr.reshape(n, -1).argmax(1), size)
    peak = corr[rows, y, x]
    quality = peak / np.maximum(corr.std(axis=(-1, -2)), 1e-12)

    def offset(index, dy, dx):
        lo = corr[rows, y-dy, x-dx]
        hi = corr[rows, (y+dy)%size, (x+dx)%size]
        fraction = .5*(hi-lo)/np.maximum(2*peak-lo-hi, 1e-12)
        return (np.where(index >= size//2, index-size, index)+fraction)*VIS_STEP*1000/600

    # Check texture agreement over the actual overlap, excluding FFT padding.
    side = before.shape[-1]
    index = np.arange(side)
    row = index[None, :, None]+np.where(y >= side, y-size, y)[:, None, None]
    col = index[None, None, :]+np.where(x >= side, x-size, x)[:, None, None]
    overlap = (row >= 0) & (row < side) & (col >= 0) & (col < side)
    shifted = after[rows[:, None, None], row % side, col % side]
    left, right = before*overlap, shifted*overlap
    norm = np.sqrt((left**2).sum((1, 2))*(right**2).sum((1, 2)))
    quality[(left*right).sum((1, 2)) < .45*norm] = 0
    return offset(x, 0, 1), -offset(y, 1, 0), quality


def cloud_vectors(images, day):
    """Three north-up frames, co-located about the middle observation."""
    size, stride = 16, 6
    if day:
        # Light along-row smoothing only on complete triples. Keep mask edges intact.
        padded = np.pad(images, ((0, 0), (0, 0), (1, 1)), mode="edge")
        smooth = (padded[..., :-2] + 8*padded[..., 1:-1] + padded[..., 2:])/10
        images = np.where(np.isfinite(smooth), smooth, images)
    blocks = np.lib.stride_tricks.sliding_window_view(
        np.asarray(images), (size, size), axis=(-2, -1))[:, ::stride, ::stride]
    valid = np.isfinite(blocks)
    count = valid.sum(axis=(-1, -2), keepdims=True)
    values = np.where(valid, blocks, 0.)
    mean = values.sum(axis=(-1, -2), keepdims=True)/np.maximum(count, 1)
    values = np.where(valid, values-mean, 0.)
    textured = values.std(axis=(-1, -2)) > (.012 if day else .25)
    keep = (textured & (count[..., 0, 0] >= .75*size**2)).all(axis=0)
    iy, ix = np.nonzero(keep)
    if not len(ix):
        return np.empty((5, 0))
    # A gentler taper retains moving texture near the small patch edges.
    taper = np.sqrt(np.hanning(size))
    window = np.outer(taper, taper)
    patches = values[:, keep]
    spectra = np.fft.rfft2(patches*window, s=(2*size, 2*size), axes=(-2, -1))
    u, v, p = phase_motion(spectra[0], spectra[1], patches[0], patches[1])
    a, b, q = phase_motion(spectra[1], spectra[2], patches[1], patches[2])
    s, t = np.hypot(u, v), np.hypot(a, b)
    peak = np.minimum(p, q)
    # Peak/std scales with FFT side for a sharp peak. Keep a margin above
    # 7 * 32/48 for the smaller patches, with both intervals required to pass.
    good = ((np.minimum(s, t) >= 3) & (np.maximum(s, t) <= 28)
            & (peak >= 5.5) & (u*a+v*b >= np.cos(np.radians(35))*s*t)
            & (np.minimum(s, t) >= .6*np.maximum(s, t)))
    x = (ix*stride+(size-images[0].shape[1])/2)*VIS_STEP
    y = -(iy*stride+(size-images[0].shape[0])/2)*VIS_STEP
    radius = np.hypot(x, y)
    good &= radius <= VIS_RADIUS
    # Peripheral cloud motion can follow the environmental flow.
    weight = np.minimum(peak, 20)*np.exp(-.5*(radius/(VIS_RADIUS/2))**2)
    # Discount repeated measurements in proportion to shared patch area.
    support = np.zeros_like(keep)
    support[iy, ix] = good
    reach = (size-1)//stride
    overlap = 1 - np.abs(np.arange(-reach, reach+1))*stride/size
    kernel = np.outer(overlap, overlap)
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(support, reach), kernel.shape)
    weight[good] /= (neighbors[support]*kernel).sum(axis=(-1, -2))
    return np.array([x, y, (u+a)/2, (v+b)/2, weight])[:, good]


def cloud_frames(args, utc, frames, day, panel=None):
    # 108 samples on either side, including a half-window beyond the fit disk.
    coords = grid(args.center, 108*VIS_STEP/NMI_KM, VIS_STEP/NMI_KM)
    segments = hsd.required_segments(*coords)
    signal_band = 4 if day else 7
    now = rules.instant(utc)
    slots = [(minutes, now-timedelta(minutes=minutes)) for minutes in (20, 10, 0)]
    urls = list(dict.fromkeys(
        hsd.segment_url(dt, band, seg)
        for minutes, dt in slots
        for band in ((13, signal_band) if minutes else (signal_band,))
        for seg in segments))
    paths = dict(zip(urls, hsd.fetch_many(urls, args.cache, max_workers=4), strict=True))

    def read_band(dt, band):
        out = np.full(coords[0].shape, np.nan)
        for seg in segments:
            url = hsd.segment_url(dt, band, seg)
            # No list of full-width segments. Only the sampled grid survives.
            try:
                path = paths[url]
                part = hsd.sample([hsd.read_hsd(path)], *coords)
            except (OSError, EOFError, ValueError, struct.error):
                path = hsd.fetch(url, args.cache, refresh=True)
                part = hsd.sample([hsd.read_hsd(path)], *coords)
            np.copyto(out, part, where=np.isfinite(part))
        return out

    images = []
    for minutes, dt in slots:
        ir = read_band(dt, 13) if minutes else hsd.sample(frames, *coords)
        signal = read_band(dt, signal_band)
        if minutes == 10 and panel is not None:
            panel.update(origin=args.center, field=(signal if day else signal-ir).astype("float32"))
        if day:
            angle = solar_zenith(dt.isoformat(), *args.center)
            signal = signal / max(np.cos(np.radians(angle)), .15)
        images.append(low_cloud(signal, ir, day))
        if minutes == 10 and panel is not None and not day:
            panel["mask"] = ~np.isfinite(images[-1])
    return images


def wind_search(args):
    return max(75., args.search*NMI_KM)


def fix_history(args):
    path = getattr(args, "history_file", None)
    if args.storm or path:
        return rules.load_history(args.storm or "single", path)[1]
    return []


def prior_ft(args, now, rows):
    recent = max((r for r in rows if now-24*rules.HOUR <= rules.instant(r["utc"]) < now),
                 key=lambda r: rules.instant(r["utc"]), default=None)
    if recent:
        return float(recent["FT"])
    if getattr(args, "seed", None):
        return rules.expand_seed(args.seed)[-1]
    return None


def ascat_fix(args, utc, rows=None, panel=None):
    now = rules.instant(utc)
    if rows is None:
        rows = fix_history(args)
    ft = prior_ft(args, now, rows)
    if ft is not None and ft > 3.5:
        return dict(used=False, reason="storm_too_strong")
    motion = estimate_motion(rows, now, args.center)
    scene, reason = None, "insufficient_coverage"
    for ref, center, half in search_windows(now, args.center, motion, args.ascat_hours):
        if scene and abs(ref-now)-half*rules.HOUR > abs(when-now):
            break
        candidate, error = ascat_nrt.retrieve(ref, center, half, wind_search(args),
                                               guard=True, motion=motion)
        if candidate is None:
            if error == "missing_credentials":
                return dict(used=False, reason=error)
            if scene is None and error != "insufficient_coverage":
                reason = error
            continue
        time = candidate.get("when") or rules.instant(candidate["summary"]["overpass_utc"])
        if scene is None or abs(time-now) < abs(when-now):
            scene, reason, when = candidate, error, time
    if reason:
        return dict(scene["summary"] if scene else {}, used=False, reason=reason)
    summary = scene["summary"]
    fix = SimpleNamespace(sensor="ASCAT", ring_detected=False, center=summary["raw_center"],
                          overpass_utc=summary["overpass_utc"], confidence=summary["confidence"])
    result = advect_fix(fix, now, rows, motion)
    result.pop("ring_detected")
    result.update(summary)
    if panel is not None and "vectors" in scene:
        x, y, *_ = scene["vectors"]
        keep = (abs(x) <= 220) & (abs(y) <= 220)
        if keep.any():
            panel.update(origin=scene.get("origin", args.center),
                         vectors=tuple(v[keep] for v in scene["vectors"]))
    return result


def vis_fix(args, utc, frames, panel=None):
    now = rules.instant(utc)
    angles = [solar_zenith((now-timedelta(minutes=m)).isoformat(), *args.center)
              for m in (20, 10, 0)]
    zenith = angles[-1]
    day = max(angles) <= 82
    if not day and min(angles) < 93:
        return dict(used=False, reason="twilight")
    try:
        images = cloud_frames(args, utc, frames, day, panel)
    except (ValueError, OSError, HTTPException, EOFError, struct.error):
        return dict(used=False, reason="unavailable")
    vectors = cloud_vectors(images, day)
    fit = solve_center(*vectors, lat=args.center[0], search_km=wind_search(args))
    if fit.confidence == "low":
        return dict(used=False, reason="insufficient_vectors" if fit.n_vectors < 8 else "low_confidence")
    target = xy_to_latlon(*fit.center, *args.center)
    if panel:
        x, y = vectors[:2]
        keep = np.hypot(x-fit.center[0], y-fit.center[1]) < 200
        panel["vectors"] = tuple(v[keep] for v in vectors[:4])
    return dict(used=True, mode="day_b04" if day else "night_b07_b13",
                solar_zenith_deg=zenith, raw_center=list(map(float, target)),
                confidence=fit.confidence, score=fit.score, shift_km=fit.shift_km,
                n_vectors=fit.n_vectors, quadrants=fit.quadrants)


def local_time(utc):
    if len(utc) >= 16 and utc[10] in "T " and utc[13] == ":":
        try:
            return rules.instant(utc)
        except ValueError:
            pass
    return None


def classify(t, step, lat, pattern="auto", allow_embc=None, no_bf=False, detected_eye=None,
             allow_eye=True):
    """Classify a centered field after eye search. None skips the history gate."""
    def with_band(result):
        if not no_bf and result["CF"] is not None and result["CF"] >= 4:
            result["auto_bf"] = auto_bf(t, step, result.setdefault("ruler", {}))
        return result

    if detected_eye is not None and (pattern == "eye" or
                                     (pattern == "auto" and allow_eye and allow_embc is None)):
        return with_band(detected_eye)
    if pattern == "shear":
        return shear(t, step)
    if pattern == "curved":
        return curved_band(t, step, lat)
    embedded = embc(t, step)
    if pattern == "embc":
        return with_band(embedded)
    # A cropped field entirely inside deep cloud cannot resolve a 24 nmi edge.
    if min(t.shape)*step < 48 and (t <= -41.5).all() and allow_embc is None:
        return embedded
    alternatives = {}
    if detected_eye is not None and pattern == "auto":
        alternatives["eye"] = with_band(detected_eye)
    if embedded["CF"] is not None:
        with_band(embedded)
        if allow_embc is None:
            return embedded
        embedded.pop("prerequisite", None)
        alternatives["embc"] = embedded
    result = curved_band(t, step, lat)
    if result["CF"] is None:
        result = shear(t, step)
    elif result.get("band_cut", -30.5) < -30.5 and result["wraps"] < .38:
        wind = shear(t, step)
        if wind["CF"] is not None and wind["CF"] > result["CF"]:
            result = wind
    if alternatives:
        alternatives["fallback"] = result
        if allow_eye and "eye" in alternatives:
            result = alternatives["eye"]
        elif allow_embc and "embc" in alternatives:
            result = embedded
        return dict(result, auto_patterns=alternatives)
    return result


def structure(t, step, report):
    """Area statistics in the core and contiguous LG extent along 360 rays."""
    center = np.array(t.shape)//2
    y, x = np.ogrid[:t.shape[0], :t.shape[1]]
    core = t[(y-center[0])**2 + (x-center[1])**2 <= (60/step)**2]
    core = core[np.isfinite(core)]
    profiles, dr = rays(t, center, step, 150)
    radius = np.logical_and.accumulate(profiles <= -53.5, axis=1).sum(axis=1)*dr
    low, high = np.percentile(radius, [10, 90])
    sectors = (profiles[:, :int(60/dr)] <= -41.5).reshape(12, -1).mean(axis=1)
    features = dict(core_p10_c=float(np.percentile(core, 10)) if core.size else None,
                    dg_frac=float(np.mean(core <= -30.5)) if core.size else 0.,
                    mg_frac=float(np.mean(core <= -41.5)) if core.size else 0.,
                    symmetry=float(1 - np.ptp(sectors)),
                    cdo_radius_nmi=float(np.sqrt(np.mean(radius**2))),
                    cdo_ratio=float(low/high) if high else 0.,
                    cdo_flatness=float(np.std(core)) if core.size else None)
    alternatives = report.get("auto_patterns", {})
    embedded = alternatives.get("embc", report)
    band = alternatives.get("fallback", report)
    features.update(auto_bf=embedded.get("auto_bf", 0.), wraps=band.get("wraps", 0.))
    return rules.pattern_features(features, report)


def measure(args, parser, interactive=False):
    base = Path(__file__).resolve().parent
    center = args.center
    step, radius = .5, 150
    cascade = getattr(args, "auto_fix", False)
    mw = getattr(args, "mw_fix", False)
    vis = getattr(args, "vis_fix", False)
    ascat = getattr(args, "ascat_fix", False)
    check_eye = cascade or ascat or mw or vis or args.pattern in ("auto", "eye")
    auto = not args.no_auto_eye and check_eye and args.search > 0
    segments = []
    if args.local:
        paths = list(args.local)
        time = local_time(args.utc)
        utc = "LOCAL" if args.utc == "latest" or (cascade and time is None) else args.utc
    else:
        extent = radius + (args.search if auto else 0)
        segments = hsd.required_segments(*grid(center, extent, 1))
        time, paths = hsd.download(args.utc, args.band, segments, args.cache)
        if getattr(args, "live", False) and args.center_utc:
            hours = (time - rules.instant(args.center_utc)) / rules.HOUR
            if hours > 0:
                motion = estimate_motion(fix_history(args), time, center)
                center = args.center = pass_center(center, motion, hours)
                required = hsd.required_segments(*grid(center, extent, 1))
                if required != segments:
                    segments = required
                    time, paths = hsd.download(time.isoformat(), args.band, segments, args.cache)
        utc = time.strftime("%Y-%m-%d %H:%M")
    frames = []
    for i, path in enumerate(paths):
        try:
            frames.append(hsd.read_hsd(path))
        except (OSError, EOFError, ValueError, struct.error):
            if args.local:
                raise
            # A pre-existing cache entry may have been truncated externally.
            hsd.fetch(hsd.segment_url(time, args.band, segments[i]), args.cache, refresh=True)
            frames.append(hsd.read_hsd(path))
    bands = {m["band_num"] for m, _ in frames}
    if len(bands) != 1:
        parser.error("不能混合通道")
    band = bands.pop()
    if cascade:
        if band != 13 and args.pattern == "embc":
            auto = check_eye = False
        ascat = mw = vis = band == 13 and time is not None
        if args.local and band < 7:
            print("可见光或近红外反射率无法生成红外 BD 图，已跳过该帧", file=sys.stderr)
            return None, None
    if ascat and band != 13:
        parser.error("--ascat-fix 仅支持 B13")
    if args.local and (vis or ascat):
        segments = [m["segment_num"] for m, _ in frames]
    if band < 7 or (vis and band != 13):
        parser.error("德法仅支持红外通道，--vis-fix 仅支持 B13")
    t = hsd.sample(frames, *grid(center, radius, step))
    if not np.isfinite(t).any():
        parser.error("窗口没有有效亮温")
    if mw and band != 13:
        parser.error("--mw-fix 仅支持 B13")

    def try_eye(field, origin, search, circular=False):
        points = find_eye(field, step, search, all_candidates=True)
        if isinstance(points, tuple):
            points = (points,)
        for point in points or ():
            dy, dx = (point-np.array(field.shape)//2)*step*NMI_KM
            if not circular or np.hypot(dx, dy) <= search*NMI_KM:
                candidate = xy_to_latlon(dx, -dy, *origin)
                check = hsd.sample(frames, *grid(candidate, radius, step))
                result = eye(check, step, require_warm=True)
                if result is not None:
                    return result, candidate, check
        return None, origin, field

    def sample_target(target):
        if not args.local or vis or ascat:
            required = hsd.required_segments(*grid(target, radius+15, 1))
            for seg in required:
                if seg not in segments:
                    path = hsd.fetch(hsd.segment_url(time, band, seg), args.cache)
                    frames.append(hsd.read_hsd(path))
                    paths.append(path)
                    segments.append(seg)
        field = hsd.sample(frames, *grid(target, radius, step))
        if not np.isfinite(field[tuple(np.array(field.shape)//2)]):
            raise ValueError("缺少中心亮温")
        return field

    rows = None
    allowed = None
    allow_eye = True
    seed = getattr(args, "seed", None)
    if (args.pattern == "auto" and (args.storm or getattr(args, "history_file", None))
            and seed != []):
        allowed = False
        if utc != "LOCAL" and not getattr(args, "init", False):
            now = rules.instant(utc)
            if seed:
                history = rules.seed_history(now, rules.expand_seed(seed))
            else:
                rows = fix_history(args)
                history = sorted((r for r in rows if "FT" in r and rules.instant(r["utc"]) < now),
                                 key=lambda r: rules.instant(r["utc"]))
                start = max((i for i, row in enumerate(history) if row.get("inputs", {}).get("init")), default=0)
                history = history[start:]
            allow_eye = rules.eye_allowed(history, now)
            allowed = rules.embc_allowed(history, now)
        if getattr(args, "ccc", False):
            allowed = None

    report = None
    source = "initial_guess"
    skipped = None
    if auto and allow_eye:
        report, center, t = try_eye(t, center, args.search)
        if report:
            source, skipped = "ir_eye", "infrared_eye"

    diagnostics = {}
    order = []
    if ascat:
        order.append("ascat_fix")
    if mw:
        order.append("mw_fix")
    if cascade and ascat and not report:
        if rows is None:
            rows = fix_history(args)
        ft = prior_ft(args, time, rows)
        if ft is not None and ft > 3.5:
            diagnostics["ascat_fix"] = dict(used=False, reason="storm_too_strong")
            order.remove("ascat_fix")
        elif ft == 3.5:
            order.reverse()
    if vis:
        order.append("vis_fix")

    for key in order:
        if skipped:
            diagnostics[key] = dict(used=False, reason=skipped)
            continue
        panel = None if getattr(args, "no_panel", False) else {}
        if key == "ascat_fix":
            info = ascat_fix(args, utc, rows, panel)
            sensor = "ascat_llcc"
        elif key == "mw_fix":
            info = microwave_fix(args, utc, panel)
            sensor = "mw_archer"
        else:
            sensor = "vis_cloud_motion"
            if time.minute % 10 or time.second or time.microsecond:
                info = dict(used=False, reason="unaligned_time")
            else:
                info = vis_fix(args, utc, frames, panel)
        diagnostics[key] = info
        if not info["used"]:
            continue
        target = info["raw_center" if key == "vis_fix" else "advected_center"]
        try:
            field = sample_target(target)
            if auto and allow_eye:
                report, center, t = try_eye(field, target, 15, circular=True)
            else:
                center, t = target, field
        except (ValueError, OSError, HTTPException, EOFError, struct.error):
            info.update(used=False, reason="infrared_unavailable")
            continue
        source = sensor
        if panel:
            diagnostics["_panel"] = panel
        skipped = "microwave_fix" if key == "mw_fix" else key

    if report is None and check_eye:
        # Only a fixed center may use a cloud-filled eye.
        report = eye(t, step)
    if diagnostics and source == "initial_guess":
        print("辅助定心未采用，保留初猜中心，详见 JSON 中的 reason", file=sys.stderr)
    if report is None and args.pattern == "eye":
        parser.error("未找到合格闭合眼")
    report = classify(t, step, center[0], args.pattern, allowed, getattr(args, "no_bf", False),
                      report, allow_eye)
    if band == 13:
        report["structure"] = structure(t, step, report)
    if not args.storm:
        report.pop("auto_patterns", None)
        if allowed and report["pattern"] == "embc":
            report["prerequisite"] = "已通过 12h 历史核验"
    report.update(diagnostics, center_source=source)
    stamp = utc.replace(":", "").replace(" ", "_").replace("-", "")
    folder = (base / "出图" / args.storm if args.storm
              else base / ("出图" if interactive else "出图/测试"))
    if (interactive or args.storm) and utc != "LOCAL":
        stamp = rules.instant(utc).strftime("%Y%m%d_%H%M")
    prefix = f"{args.storm}_" if args.storm else ""
    path = args.output or folder / f"{prefix}{stamp}_B{band:02}_BD.png"
    report.update(utc=utc, band=band, input_center=args.center, center=center,
                  min_c=float(np.nanmin(t)), png=str(path),
                  segments=[str(p) for p in paths])
    return report, t


def frame_inputs(report):
    report.pop("note", None)
    report.pop("prerequisite", None)
    inputs = dict(utc=report["utc"], center=list(map(float, report["center"])),
                  pattern=report["pattern"], CF=report["CF"],
                  center_source=report.get("center_source", "initial_guess"))
    if "structure" in report:
        inputs["structure"] = report["structure"]
    if "auto_bf" in report:
        inputs["auto_bf"] = report["auto_bf"]
    if "cold_start_ok" in report:
        inputs["cold_start_ok"] = report["cold_start_ok"]
    if "auto_patterns" in report:
        inputs["auto_patterns"] = {
            name: {k: v for k, v in candidate.items() if k != "ruler"}
            for name, candidate in report["auto_patterns"].items()}
    for key in ("ascat_fix", "mw_fix", "vis_fix", "input_center", "image_utc", *rules.GEOMETRY):
        if key in report:
            inputs[key] = report[key]
    return inputs


def apply_row(report, row, storm):
    # Replay may select a different geometry, including on a backfill.
    candidates = report.pop("auto_patterns", {})
    if candidates and report["pattern"] != row["pattern"]:
        for candidate in candidates.values():
            for key in candidate:
                report.pop(key, None)
        report.update(next(c for c in candidates.values() if c["pattern"] == row["pattern"]))
    report.update(row, storm=storm)
    if "structure" in row["inputs"]:
        report["structure"] = row["inputs"]["structure"]


def last_fix(rows, now):
    def valid(row):
        center = row.get("center")
        return (isinstance(center, (list, tuple)) and len(center) == 2
                and all(type(v) in (int, float) and abs(v) <= limit
                        for v, limit in zip(center, (90, 180))))

    return max((row for row in rows if valid(row) and rules.instant(row["utc"]) < now),
               key=lambda row: rules.instant(row["utc"]), default=None)


def interpolate_center(start, end, fraction):
    def vector(center):
        lat, lon = np.radians(center)
        return np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])

    point = (1 - fraction)*vector(start) + fraction*vector(end)
    length = np.linalg.norm(point)
    if length < 1e-12:
        raise ValueError("两次定位互为对跖点，无法内插中心")
    x, y, z = point / length
    return [float(np.degrees(np.arctan2(z, np.hypot(x, y)))), float(np.degrees(np.arctan2(y, x)))]


def missing_slots(rows, start, now):
    margin = 1.5 * rules.HOUR
    if now - start <= 7.5 * rules.HOUR:
        return
    if now - start > 48 * rules.HOUR:
        raise ValueError("距上次定位超过 48 小时，路径内插误差过大，请先手动补一帧中间时次或新建风暴 ID")
    times = [rules.instant(row["utc"]) for row in rows]
    slot = start.replace(hour=start.hour // 6 * 6, minute=0, second=0, microsecond=0)
    while slot < now - margin:
        if slot > start + margin and all(abs(slot - t) > margin for t in times):
            yield slot
        slot += 6 * rules.HOUR


def official_centers(storm):
    token = storm.partition("-")[0]
    if not re.fullmatch(r"T?(?:\d{4}|\d{6})|(?:WP|SH|IO|CP|EP)\d{6}|"
                        r"(?:\d{2}){1,3}(?:[WSPABCE]|WP|SH|IO|CP|EP)", token, re.I):
        return {}
    try:
        # replay_track 优先读取同名文件，自动回补只接受在线编号。
        if Path(token).is_file():
            return {}
        return {rules.instant(p["utc"]): [p["lat"], p["lon"]]
                for p in hsd.replay_track(token)["points"]}
    except (OSError, HTTPException, ValueError, KeyError):
        return {}


def catchup(args, parser, current):
    now = rules.instant(current["utc"])
    _, rows = rules.load_history(args.storm, args.history_file)
    anchor = last_fix(rows, now)
    fills, images = [], {}
    if not anchor:
        return fills, images
    start = rules.instant(anchor["utc"])
    slots = list(missing_slots(rows, start, now))
    centers = official_centers(args.storm) if slots and getattr(args, "official", False) else {}
    for slot in slots:
        nearest = min(centers, key=lambda time: abs(time-slot), default=None)
        if nearest is not None and abs(nearest-slot) <= 0.5 * rules.HOUR:
            guess = centers[nearest]
        else:
            guess = interpolate_center(anchor["center"], current["center"], (slot-start)/(now-start))
        options = argparse.Namespace(center=guess, storm=args.storm, band=args.band,
                                     cache=args.cache, local=None, output=None,
                                     pattern="auto", no_auto_eye=False, search=45, auto_fix=False,
                                     history_file=args.history_file, no_bf=getattr(args, "no_bf", False))
        frame, field = measure_replay(options, parser, slot)
        if frame is None:
            print(f"警告：{slot.isoformat()} 及临近时次缺帧，跳过回补", file=sys.stderr)
            continue
        if getattr(args, "official", False):
            align_slot(frame, slot)
        trend = args.trend
        if trend is None and not anchor.get("inputs", {}).get("structure"):
            trend = anchor.get("trend")
        fills.append(dict(frame_inputs(frame), trend=trend,
                          ci_rule=args.ci_rule, rate=None))
        if not args.dry_run and not args.history_file:
            images[rules.stamp(frame["utc"])] = frame, field
    return fills, images


def tropical_point(point, source):
    if point.get("storm_class") is not None:
        return point["storm_class"] in (2, 3, 4, 5)
    status = point.get("status")
    if not status:
        return source == "local"
    return status in {"TD", "TS", "TY", "ST", "TC", "HU", "SD", "SS"} or (
        status == "DB" and (point.get("wind_kt") or 0) >= 20)


def replay_points(track, step=6., start=None, end=None):
    lower = rules.instant(start) if start else None
    upper = rules.instant(end) if end else None
    if lower and upper and lower > upper:
        raise ValueError("--start 不能晚于 --end")
    operational = rules.instant("2015-07-07T00:00Z")
    points = track["points"]
    if upper is None:
        last = next((p for p in reversed(points) if tropical_point(p, track["source"])), None)
        if last is None:
            return []
        upper = rules.instant(last["utc"])
    started = lower is not None
    eligible = []
    for point in points:
        time = rules.instant(point["utc"])
        if time > upper:
            break
        if time < operational or (lower and time < lower) or not hsd.on_disk(point["lat"], point["lon"]):
            continue
        if not started:
            if not tropical_point(point, track["source"]):
                continue
            started = True
        eligible.append((time, point))
    if not eligible:
        return []
    # Anchor the grid at UTC midnight, retaining the original fixes (no interpolation).
    origin = eligible[0][0].replace(hour=0, minute=0, second=0, microsecond=0)
    interval = step * 3600
    aligned = [point for time, point in eligible if (time-origin).total_seconds() % interval < 1e-6]
    if aligned and 86400 % interval == 0:
        return aligned
    selected = []
    last = None
    for time, point in eligible:
        if last is None or (time-last).total_seconds() >= interval:
            selected.append(point)
            last = time
    return selected


def replay_seed(source, wind):
    table = rules.JMA if source == "jma" else rules.WIND
    index = min(range(len(table)), key=lambda i: abs(table[i]-wind))
    return [1 + index/2]


def align_slot(report, slot):
    if rules.instant(report["utc"]) != slot:
        report["image_utc"] = rules.stamp(report["utc"])
    report["utc"] = rules.stamp(slot.isoformat())


def measure_replay(args, parser, target):
    for time in hsd.nearby_times(target):
        args.utc = rules.stamp(time.isoformat())
        try:
            return measure(args, parser)
        except HTTPError as exc:
            if exc.code not in (403, 404):
                raise
    return None, None


def replay(args, parser, track):
    points = replay_points(track, args.step, args.start, args.end)
    total = len(points)
    summary = dict(source=track["source"], storm=args.storm, total_frames=total,
                   processed_frames=0, skipped_frames=0, failed_frames=0, last_frame=None)
    _, rows = rules.load_history(args.storm, args.history_file)
    completed = [rules.instant(row["utc"]) for row in rows if not row.get("seeded")]
    with ExitStack() as stack:
        directory = None
        # Give read-only simulations a private, cumulative history for measure and record.
        if args.dry_run or args.history_file:
            directory = Path(stack.enter_context(TemporaryDirectory()))
            history = directory / (args.storm + ".json")
            history.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
        for index, point in enumerate(points, 1):
            target = rules.instant(point["utc"])
            progress = f"[{index}/{total}]"
            if not args.init and any(abs(time-target) <= 1.5*rules.HOUR for time in completed):
                summary["skipped_frames"] += 1
                print(f"{progress} 跳过已完成 {point['utc']}", file=sys.stderr)
                continue
            frame = argparse.Namespace(**vars(args))
            frame.center = [point["lat"], point["lon"]]
            if args.output and total > 1:
                frame.output = args.output.with_name(f"{args.output.stem}_{target:%Y%m%d_%H%M}{args.output.suffix}")
            if directory:
                frame.history_file = history
            if summary["processed_frames"]:
                frame.init, frame.seed = False, None
            wind = point.get("wind_kt")
            auto_seed = (not rows and not summary["processed_frames"] and not frame.init
                         and frame.seed is None and wind is not None and wind >= 35)
            if auto_seed:
                frame.seed = replay_seed(track["source"], wind)
            try:
                report, field = measure_replay(frame, parser, target)
            except (OSError, HTTPException, EOFError, struct.error, ValueError) as exc:
                reason = str(exc)
                report = None
            else:
                reason = "目标及邻近影像均缺帧"
            if report is None:
                summary["failed_frames"] += 1
                print(f"{progress} 警告：{point['utc']} {reason}，跳过", file=sys.stderr)
                continue
            if (auto_seed and report["pattern"] == "eye" and report.get("cold_start_ok", True)
                    and not (frame.ccc or frame.unclear_dt)
                    and (frame.manual_dt is not None or report.get("CF") is not None)):
                frame.seed = None
            if directory:
                frame.history_file, frame.dry_run = None, False
            finish_frame(frame, parser, report, field, directory)
            summary["processed_frames"] += 1
            last = {key: report[key] for key in ("FT", "CI", "pattern", "png")}
            last["center_source"] = report.get("center_source", "initial_guess")
            last["utc"] = rules.stamp(report["utc"])
            summary["last_frame"] = last
            print(f"{progress} {last['utc']} -> {last['FT']}/{last['CI']} "
                  f"({last['pattern']}, {last['center_source']})", file=sys.stderr)
    return summary


def rename_storm(old_id, new_id, records_dir=None, plots_dir=None):
    if old_id == new_id or not all(re.fullmatch(r"[\w-][\w.-]*", s) for s in (old_id, new_id)):
        raise ValueError("请提供两个不同且合法的风暴 ID")
    records = Path(records_dir or rules.RECORDS)
    plots = Path(plots_dir or PLOTS)
    old, new = (records / f"{s}.json" for s in (old_id, new_id))
    old_md, new_md = (records / f"{s}_报文.md" for s in (old_id, new_id))
    src, dst = plots / old_id, plots / new_id
    if not old.is_file():
        raise FileNotFoundError(f"找不到旧档案 {old}")
    if src.is_symlink() or (src.exists() and not src.is_dir()):
        raise ValueError(f"无效的旧出图目录 {src}")
    moves = [(p, p.with_name(new_id + p.name[len(old_id):]))
             for p in src.glob(f"{old_id}_*") if p.is_file()]
    for path in (new, new_md, dst, *(target for _, target in moves)):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"目标已存在 {path}")

    _, rows = rules.load_history(old_id, directory=records)
    updated = 0
    for row in rows:
        if not row.get("seeded"):
            row["bulletin"] = row["bulletin"].replace(f"SATFIX {old_id} ", f"SATFIX {new_id} ")
            updated += 1
    timeline = rules._timeline(new_id, rows)
    body = json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with ExitStack() as rollback:
        for source, target in moves:
            source.rename(target)
            rollback.callback(target.rename, source)
        if src.exists():
            src.rename(dst)
            rollback.callback(dst.rename, src)
        for path, content in ((new, body), (new_md, timeline)):
            rules._atomic_write(path, content)
            rollback.callback(path.unlink)
        if old_md.exists():
            previous = old_md.read_bytes()
            old_md.unlink()
            rollback.callback(old_md.write_bytes, previous)
        old.unlink()
        rollback.pop_all()
    return dict(old_storm=old_id, new_storm=new_id, records_updated=updated, renamed_files=len(moves))


def jtwc_number(code, year):
    atcf = re.fullmatch(r"(WP|SH|IO|EP|CP)(\d{2})(\d{2}|\d{4})?", code)
    if atcf:
        basin, number, season = atcf.groups()
        region = "S" if basin == "SH" else hsd.SUFFIX[basin]
    else:
        match = re.fullmatch(r"(\d{4}|\d{2})?(\d{2})([WPSABEC]|SH|IO|WP|EP|CP)", code)
        if not match:
            return code, {code}
        season, number, region = match.groups()
        basin = hsd.BASINS.get(region, region).upper()
    season = season or year
    if len(season) == 2:
        season = "20" + season
    prefix = season + number
    aliases = {basin + number + season, prefix + basin}
    aliases.update(prefix + r for r, b in hsd.BASINS.items() if b.upper() == basin)
    return prefix + region, aliases


def active_storm_id(fix):
    year = fix["utc"][:4]
    code = str(fix["id"]).upper()
    source = fix["source"].upper()
    name = hsd.storm_name(fix.get("name") or "")
    legacy = f"{source}-{year}-{code}"
    if source == "JMA":
        digits = code.removeprefix("T")
        number = (year[2:] + digits.zfill(2))[-4:] if digits.isdigit() else code
        aliases = {number, legacy}
        if not name:
            number = legacy
    else:
        number, aliases = jtwc_number(code, year)
        aliases.add(legacy)
    suggested = number + (f"-{name}" if name else "")
    existing = sorted(p.stem for p in rules.RECORDS.glob("*.json") if p.is_file())
    for storm in existing:
        if any(storm.upper() == a or storm.upper().startswith(a + "-") for a in aliases):
            return storm
    if name:
        for storm in existing:
            if storm.casefold().endswith("-" + name.casefold()):
                return storm
    return suggested


def active_options(fix, storm):
    time = rules.instant(fix["utc"])
    slot = time.replace(hour=time.hour // 6 * 6, minute=0, second=0, microsecond=0)
    utc = rules.stamp(slot.isoformat())
    _, rows = rules.load_history(storm)
    saved = any(not r.get("seeded") and abs(rules.instant(r["utc"])-slot) <= 1.5*rules.HOUR
                for r in rows)
    if saved:
        prompt = f"最新整点 {utc} 已在档，[回车] 速览实时最新帧（不写正式档案） / 输入 r 重算该整点"
    else:
        prompt = f"[回车] 归档最新整点 {utc}（自动补齐漏帧） / 输入 l 仅速览实时最新帧"
    options = shlex.split(input(prompt + "（可附加规则参数）："))
    choice = ""
    if options and options[0].lower() in ("l", "r"):
        choice = options.pop(0).lower()
    if choice == "l" or (saved and not choice):
        return ["--live", "--center-utc", fix["utc"], *options]
    anchor = last_fix(rows, slot)
    if (anchor and 7.5*rules.HOUR < slot-rules.instant(anchor["utc"]) <= 48*rules.HOUR
            and not any(f in options for f in ("--no-catchup", "--init", "--catchup"))):
        options.append("--catchup")
    return ["--utc", utc, *options]


FIX_FLAGS = ("--auto-fix", "--no-auto-fix", "--ascat-fix", "--mw-fix", "--vis-fix")


def interactive_args(entry, tracks=None):
    if entry == "4":
        return ["--rename", input("旧风暴 ID：").strip(), input("新风暴 ID：").strip()]
    if entry == "3":
        value = input("JMA 编号、JTWC 编号或本地路径文件：").strip()
        if not Path(value).is_file() and not Path(value).drive:
            value = " ".join(shlex.split(value))
        track = hsd.replay_track(value)
        if tracks is not None:
            tracks[value] = track
        points = replay_points(track)
        if points:
            print(f"默认复盘 {points[0]['utc']} 至 {points[-1]['utc']}，共 {len(points)} 帧")
        else:
            print("默认范围内无有效帧，可指定 --start 或 --end")
        storm = input(f"风暴 ID（回车使用 {track['storm']}）：").strip() or track["storm"]
        print("默认按官方路径或所选文件定位并搜红外眼，需极轨或导风重定心可加 --auto-fix。")
        options = shlex.split(input("规则/复盘参数（默认每 6 小时，可加 --step、--start、--end）："))
        return ["--replay", value, "--storm", storm, *options]
    utc = "latest"
    args = []
    storm = ""
    if entry == "1":
        live = hsd.active_storms()
        print(live["status"])
        for i, fix in enumerate(live["storms"], 1):
            print(i, fix["source"], fix["id"], fix["name"], fix["utc"], fix["center"])
        if not live["storms"]:
            return None
        choice = int(input("选择序号："))
        if not 1 <= choice <= len(live["storms"]):
            raise ValueError("序号超出范围")
        fix = live["storms"][choice-1]
        storm = active_storm_id(fix)
        args.extend(["--center", *map(str, fix["center"])])
    else:
        if entry != "2":
            args.extend(["--local", *shlex.split(entry)])
        fields = input("UTC 纬度 经度（如 2021-04-17T18:00 12.7 128.3）：").split()
        if entry != "2" and len(fields) == 2:
            fields.insert(0, "latest")
        utc, lat, lon = fields
        args.extend(["--utc", utc, "--center", lat, lon])
    storm = input(f"风暴 ID（回车使用 {storm or '单帧模式'}）：").strip() or storm
    if storm:
        args.extend(["--storm", storm])
    if entry == "1":
        args.extend(active_options(fix, storm))
    elif storm:
        prompt = "可选规则参数（如 --trend D --rate rapid）："
        if not (rules.RECORDS / f"{storm}.json").exists():
            prompt = "首次建档规则参数（初生扰动直接回车，清晰成眼台风自动冷启动，其余半途起报输 --seed，也可指定 --seed 4.5 5.0）："
        elif entry == "2":
            now = datetime.now(timezone.utc) if utc == "latest" else rules.instant(utc)
            try:
                _, rows = rules.load_history(storm)
            except json.JSONDecodeError:
                rows = []
            anchor = last_fix(rows, now)
            if anchor and now - rules.instant(anchor["utc"]) > 7.5 * rules.HOUR:
                prompt = "检测到距上次定位已超 6h，可选规则参数（加 --catchup 自动补齐中间整点，如 --catchup --trend D）："
        args.extend(shlex.split(input(prompt[:-1] + "，趋势和 CCC 自动判断，可用 --trend、--ccc 或 --no-ccc 覆写，默认自动定心，可加 --no-auto-fix 或指定 --ascat-fix、--mw-fix、--vis-fix：")))
    if (entry != "1" or "--live" in args) and not any(flag in args for flag in FIX_FLAGS):
        args.append("--auto-fix")
    return args


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utc", default="latest")
    parser.add_argument("--center-utc", help="实时速览初猜位置对应的 UTC")
    parser.add_argument("--live", action="store_true", help="只读速览最新影像")
    parser.add_argument("--rename", nargs=2, metavar=("旧ID", "新ID"))
    parser.add_argument("--center", nargs=2, type=float)
    parser.add_argument("--list-storms", action="store_true")
    parser.add_argument("--interactive", help="回车运行舒力基示例，1 查询活跃风暴，2 指定历史单帧，3 历史台风全自动复盘，4 风暴档案改名")
    parser.add_argument("--replay", help="历史风暴编号或路径文件")
    parser.add_argument("--step", type=float, default=6.)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--print-bulletin", action="store_true", help="向 stderr 输出 SATFIX 报文")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--no-panel", action="store_true", help="关闭物理定心证据副图")
    parser.add_argument("--storm")
    parser.add_argument("--catchup", action="store_true", help="自动回补缺失的 UTC 整 6 小时帧")
    parser.add_argument("--no-catchup", action="store_true", help="关闭活跃风暴自动回补")
    parser.add_argument("--auto-fix", action="store_true", help="B13 四级动态定心")
    parser.add_argument("--no-auto-fix", action="store_true", help="关闭全部辅助定心")
    parser.add_argument("--ascat-fix", action="store_true", help="无闭合红外眼时尝试 ASCAT 海面风定心")
    parser.add_argument("--ascat-hours", type=float, default=5., help="ASCAT 前后搜索小时数")
    parser.add_argument("--mw-fix", action="store_true", help="无闭合红外眼时尝试微波定心")
    parser.add_argument("--vis-fix", action="store_true", help="尝试昼夜三帧低云导风定心")
    parser.add_argument("--mw-hours", type=float, default=6., help="微波过境前后搜索小时数")
    parser.add_argument("--seed", nargs="*", type=float, metavar="FT",
                        help="半途起报，留空按人工 DT 或当帧 BDO CF 冷启动，也可提供 1、2 或 4 个历史 FT 值")
    parser.add_argument("--trend", choices=["D", "S", "W"])
    parser.add_argument("--rate", choices=rules.RATES)
    parser.add_argument("--bf", type=float, choices=[.5, 1.])
    parser.add_argument("--no-bf", action="store_true", help="关闭自动外带测量")
    parser.add_argument("--pt", type=rules.grade)
    parser.add_argument("--manual-dt", type=rules.grade)
    parser.add_argument("--ci-rule", choices=["beven", "1984"], default="beven")
    parser.add_argument("--history-file", type=Path)
    ccc = parser.add_mutually_exclusive_group()
    ccc.add_argument("--ccc", action="store_true", help="强制进入 CCC")
    ccc.add_argument("--no-ccc", action="store_true", help="禁止本帧自动进入 CCC")
    for name in ("unclear-dt", "allow-ri", "init", "dry-run"):
        parser.add_argument("--" + name, action="store_true")
    parser.add_argument("--band", type=int, choices=range(7, 17), default=13)
    parser.add_argument("--local", "--files", type=Path, nargs="+")
    parser.add_argument("--cache", type=Path, default=base / "缓存")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pattern", choices=["auto", "eye", "embc", "curved", "shear"], default="auto")
    parser.add_argument("--no-auto-eye", action="store_true")
    parser.add_argument("--search", type=float, default=45, help="搜眼半宽 nmi")

    tracks = {}

    def parse_args(options=None):
        args = parser.parse_args(options)
        if args.interactive is not None and (args.live or args.rename):
            parser.error("请在交互菜单中选择速览或改名，或单独使用 --live 或 --rename")
        if args.rename and (args.replay is not None or args.live or args.local or args.catchup or args.list_storms):
            parser.error("--rename 不能与 --replay、--live、--local、--catchup 或 --list-storms 同用")
        if args.live:
            if not args.storm or args.replay is not None or args.local or args.catchup or args.init or args.list_storms:
                parser.error("--live 需要 --storm，不能与 --replay、--local、--catchup、--init 或 --list-storms 同用")
            args.utc, args.dry_run = "latest", True
            if not (args.ascat_fix or args.mw_fix or args.vis_fix):
                args.auto_fix = True
        if args.no_catchup:
            args.catchup = False
        if not 0 < args.step < float("inf"):
            parser.error("--step 须为有限正数")
        if args.replay is not None:
            if args.local or args.catchup:
                parser.error("--replay 不能与 --local 或 --catchup 同用")
            if not 0 <= args.search <= 100:
                parser.error("搜眼范围须为 0–100 nmi")
            if args.replay not in tracks:
                tracks[args.replay] = hsd.replay_track(args.replay)
            args.storm = args.storm or tracks[args.replay]["storm"]
        if args.no_auto_fix:
            args.auto_fix = args.ascat_fix = args.mw_fix = args.vis_fix = False
        elif args.auto_fix:
            args.ascat_fix = args.mw_fix = args.vis_fix = False
            if not (0 < args.ascat_hours < float("inf") and 0 < args.mw_hours < float("inf")):
                parser.error("辅助定心搜索时长须为有限正数")
        if args.ascat_fix and (args.band != 13 or not 0 < args.ascat_hours < float("inf")):
            parser.error("--ascat-fix 需 B13 和正数 --ascat-hours")
        if args.mw_fix and (args.band != 13 or not 0 < args.mw_hours < float("inf")):
            parser.error("--mw-fix 需 B13 和正数 --mw-hours")
        if args.vis_fix and args.band != 13:
            parser.error("--vis-fix 仅支持 B13")
        if args.local:
            dt = local_time(args.utc)
            if args.vis_fix and (dt is None or dt.minute % 10 or dt.second or dt.microsecond):
                parser.error("--local 与 --vis-fix 同用须指定整十分钟 ISO --utc 日期和时间")
            if (args.ascat_fix or args.mw_fix) and dt is None:
                flag = "--ascat-fix" if args.ascat_fix else "--mw-fix"
                parser.error(f"--local 与 {flag} 同用须指定 ISO --utc 日期和时间")
        if args.catchup and (not args.storm or args.local or args.init):
            parser.error("--catchup 必须配合 --storm 使用，且不能与 --local 或 --init 同用")
        try:
            rules.validate_seed(args.storm, args.init, args.seed)
        except ValueError as exc:
            parser.error(str(exc))
        return args

    args = parse_args()
    if args.list_storms:
        print(json.dumps(hsd.active_storms(), ensure_ascii=False, indent=2))
        return
    interactive = args.interactive is not None
    active = args.interactive == "1"
    preview = args.preview
    if interactive:
        with redirect_stdout(sys.stderr):
            options = interactive_args(args.interactive, tracks)
        if options is None:
            return
        if args.no_catchup:
            options.append("--no-catchup")
        if args.no_auto_fix:
            options.append("--no-auto-fix")
        elif args.auto_fix and not any(flag in options for flag in FIX_FLAGS):
            options.append("--auto-fix")
        elif args.ascat_fix or args.mw_fix or args.vis_fix:
            options = [option for option in options if option != "--auto-fix"]
            options.extend(flag for flag in ("--ascat-fix", "--mw-fix", "--vis-fix")
                           if getattr(args, flag[2:].replace("-", "_")))
        if args.no_panel:
            options.append("--no-panel")
        args = parse_args(options)
    if args.rename:
        print(json.dumps(rename_storm(*args.rename), ensure_ascii=False))
        return
    args.official = active and not args.live
    if args.replay is not None:
        summary = replay(args, parser, tracks[args.replay])
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        if (preview or args.preview) and summary["last_frame"]:
            subprocess.run(["/usr/bin/open", summary["last_frame"]["png"]], check=True)
        return
    if args.live:
        rows = fix_history(args)
        if not args.center:
            anchor = last_fix(measured_rows(rows), datetime.now(timezone.utc))
            if anchor:
                args.center, args.center_utc = anchor["center"], anchor["utc"]
        if args.output is None:
            args.output = PLOTS / args.storm / f"{args.storm}_latest_B{args.band:02}_BD.png"
        protected = [rules.RECORDS / f"{args.storm}{suffix}" for suffix in (".json", "_报文.md")]
        if args.history_file:
            protected.append(args.history_file)
        if any(args.output.resolve() == path.resolve()
               or (args.output.exists() and path.exists() and args.output.samefile(path))
               for path in protected):
            parser.error("--live 输出不能覆盖历史档案")
    if not args.center:
        parser.error("请指定 --center 纬度 经度")
    if args.auto_fix and args.storm and args.local and local_time(args.utc) is None:
        print("本地帧缺少完整 UTC，仅生成单帧图，不写入历史", file=sys.stderr)
        args.storm = None
    if args.storm and args.local and args.utc == "latest":
        parser.error("本地文件写入历史须指定 --utc")
    if not (-90 <= args.center[0] <= 90 and -180 <= args.center[1] <= 180 and 0 <= args.search <= 100):
        parser.error("请检查经纬度及搜眼范围 (0–100 nmi)")
    if args.official:
        slot = rules.instant(args.utc)
        report, t = measure_replay(args, parser, slot)
        if report is None:
            raise FileNotFoundError("整点及邻近影像均缺帧")
        align_slot(report, slot)
    else:
        report, t = measure(args, parser, interactive)
    if report is None:
        return
    finish_frame(args, parser, report, t)
    if interactive or args.print_bulletin:
        print(report["bulletin"], file=sys.stderr)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if preview:
        subprocess.run(["/usr/bin/open", report["png"]], check=True)


def finish_frame(args, parser, report, t, directory=None):
    panel = report.pop("_panel", None)
    if args.storm:
        inputs = {k: vars(args)[k] for k in ("trend", "rate", "bf", "pt", "manual_dt",
                  "unclear_dt", "ccc", "no_ccc", "allow_ri", "init", "ci_rule")}
        inputs.update(frame_inputs(report))
        fills, images = catchup(args, parser, report) if args.catchup else ([], {})

        def draw_fill(row):
            frame, field = images[row["utc"]]
            apply_row(frame, row, args.storm)
            render(Path(frame["png"]), field, frame["center"], .5, frame)

        row = rules.record(args.storm, inputs, seed=args.seed, dry_run=args.dry_run, directory=directory,
                           history_file=args.history_file, backfills=fills, on_backfill=draw_fill)
        apply_row(report, row, args.storm)
        if args.catchup:
            report["backfilled"] = [rules.stamp(item["utc"]) for item in fills]
    else:
        report["bulletin"] = rules.format_bulletin(report)
    path = Path(report["png"])
    if panel and not args.no_panel:
        report["_panel"] = panel
    del panel
    try:
        render(path, t, report["center"], .5, report)
    finally:
        report.pop("_panel", None)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, EOFError, struct.error) as exc:
        raise SystemExit(f"分析失败：{exc}") from exc
