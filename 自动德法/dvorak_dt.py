"""Single-frame BD diagnostics. Arrays have north at the top and odd side length."""
import argparse
from collections import namedtuple
from contextlib import ExitStack, redirect_stdout
from tempfile import TemporaryDirectory
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
from itertools import groupby
from urllib.error import HTTPError, URLError
import sys
import json
import re
import shlex
from pathlib import Path
import struct
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zhuifeng_common import open_preview, split_dragged_paths

import center_fix
import dvorak_plot as plot
import dvorak_rules as rules
import grid_ir
import hsd_inputs as hsd

PLOTS = Path(__file__).resolve().parent / "出图"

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


def find_eye(t, step, search=45, core=75, *, all_candidates=False, with_stage=False):
    """Return centers in search order. with_stage=True adds a cloud-filled flag."""
    candidates = _eye_centers(t, step, search, core)
    if not with_stage:
        candidates = (center for center, stage in candidates)
    elif with_stage != "detail":
        candidates = ((center, stage == "filled") for center, stage in candidates)
    return candidates if all_candidates else next(candidates, None)


def _valid_eye(t, step, stage, center=None):
    if stage == "filled":
        result = eye(t, step, center)
        if result and result["E_level"] in ("B", "W", "CMG") and result["EA"] is not None:
            return result
        return None
    result = eye(t, step, center, require_warm=True)
    if not result:
        return None
    if stage == "lg" and result.get("E_level") != "OW":
        return result
    if (stage == "mg" and result["E_level"] not in ("OW", "DG")
            and result["widths_nmi"].get("MG", 0) >= 42 and result["eye_c"] >= -5.):
        return result


def _eye_centers(t, step, search, core):
    # Keep LG nomination cheap and avoid retrying its centers at MG.
    lg_centers = set()
    for stage, cut in (("lg", -53.5), ("mg", -41.5), ("filled", -63.5)):
        for center in _wall_centers(t, step, search, core, stage == "filled", cut):
            if stage == "lg":
                lg_centers.add(center)
            elif stage == "mg" and center in lg_centers:
                continue
            elif _valid_eye(t, step, stage, center) is None:
                continue
            yield center, stage


def _wall_centers(t, step, search, core, filled, cut):
    mid = np.array(t.shape)//2
    half = min(int((search+42)/step), min(mid))
    y, x = mid-half
    window = t[y:y+2*half+1, x:x+2*half+1]
    enclosed = None
    if not (window < cut).any():
        return
    checked = set()
    ray_offsets = None
    # Reject components open to the search perimeter, including warm ocean.
    # Group OW and WMG together so isolated hot pixels do not shift the eye.
    thresholds = (-41.5, -53.5, -63.5) if filled else (-30.5, 9)
    finite = np.isfinite(window)
    for threshold in thresholds:
        warm = finite & (window >= threshold)
        if not warm.any() or warm.all():
            continue
        regions = [runs for runs in components(warm)
                   if not any(row in (0, len(window)-1) or a == 0 or b == window.shape[1] for row, a, b in runs)]
        if not regions:
            continue
        # A closed wall must separate its warm interior from the exterior.
        # Warm walls may extend beyond the search box. A cloud-filled cavity
        # must be isolated even at the B cut within the expanded window.
        if enclosed is None:
            field = window if filled else t
            enclosed = np.zeros_like(field, dtype=bool)
            for region in components(~(field < cut)):
                if any(row in (0, len(field)-1) or a == 0 or b == field.shape[1] for row, a, b in region):
                    continue
                for row, a, b in region:
                    enclosed[row, a:b] = True
            if not filled:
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
        for peak, _, center in sorted(candidates, reverse=True):
            if filled and peak >= -30.5:
                continue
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
            wall = closed_run(cold, with_inner=True)
            if wall is None:
                continue
            # Use the innermost closed boundary, even with multiple walls.
            _, _, inner = wall
            # The MG outer slope may extend beyond the paired inner ring.
            if not filled and cut <= -53.5 and diameters(inner*(step/2))[0] > 80:
                continue
            yield center


def closed_run(mask, floor=None, *, with_inner=False, with_fallback=False):
    """Track overlapping runs through 359→0. Only independent runs define a boundary.

    Optionally append the independent boundary and/or the innermost thickness
    path (which may use the existing floor) to the widest start/end pair.
    """
    def result(best, inner, nearest):
        if with_inner:
            best = (*best, inner)
        if with_fallback:
            best = (*best, nearest)
        return best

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
        pair = starts, ends
        return result(pair, starts if independent.all() else None, pair)
    # Start on the ray with fewest possible runs.
    pivot = np.argmin(np.diff(offsets))
    best = inner = nearest = None
    best_width = 0
    for seed in range(offsets[pivot], offsets[pivot+1]):
        paths = {seed: ends[seed]-starts[seed]}
        # Runs can split and rejoin even for one seed. Track the innermost
        # independent predecessor separately from the widest path.
        near = {seed: seed} if independent[seed] and inner is None and with_inner else {}
        wide_parents, near_parents, floor_parents = [], [], []
        for k in range(1, 360):
            a = (pivot+k) % 360
            links = {}
            outward = {}
            inward = {}
            closest_any = {}
            for idx in range(offsets[a], offsets[a+1]):
                options = [(width, prev) for prev, width in paths.items()
                           if starts[idx] < ends[prev] and ends[idx] > starts[prev]]
                if options:
                    width, prev = max(options)
                    links[idx] = min(width, ends[idx]-starts[idx])
                    outward[idx] = prev
                    if with_fallback and nearest is None:
                        # Runs on each ray are ordered by radius. Every option
                        # is reachable from this seed, including clipped runs.
                        closest_any[idx] = min(p for _, p in options)
                    if near and independent[idx]:
                        closest = min((p for _, p in options if p in near), default=None)
                        if closest is not None:
                            inward[idx] = closest
            if not links:
                break
            wide_parents.append(outward)
            near_parents.append(inward)
            floor_parents.append(closest_any)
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
                if with_fallback and nearest is None:
                    chosen = trace(min(i for _, i in closed), floor_parents)
                    nearest = starts[chosen], ends[chosen]
    return None if best is None else result(best, inner, nearest)


def diameters(inner):
    # Feret diameters, invariant to a displaced measurement origin.
    spans = np.ptp(np.outer(COS[:180], inner*COS) + np.outer(SIN[:180], inner*SIN), axis=1)
    return float(spans.max()), float(spans.min())


def _layer_number(widths, scale):
    """Select the level discretely, then center its score on half coverage."""
    for level, (minimum, number) in scale.items():
        if widths.get(level, 0) < minimum:
            continue
        grades = sorted({grade for _, grade in scale.values()})
        if number == grades[-1]:
            return level, float(number)
        upper = grades[grades.index(number) + 1]
        # Equal grades share the shallowest threshold.
        limit = min(width for width, grade in scale.values() if grade == upper)
        coverage = max(widths.get(key, 0.) for key, anchor in scale.items()
                       if anchor == (limit, upper))
        # One extra qualifying width restores the current grade at most.
        floor = .5 * min(1., (widths[level] - minimum) / minimum)
        fraction = max(floor, coverage / limit)
        score = number + (fraction - .5) * (upper - number)
        return level, round(float(max(grades[0], score)), 1)
    return None, None


def eye_number(widths):
    return _layer_number(widths, EYE)


def _eye_adjustment(ring, peak):
    wmg, ow, *colder = EA[ring]
    cuts = plot.CUTS[1:]  # Finite EA columns W through OW.
    centers = (cuts[:-2] + cuts[1:-1]) / 2
    # Use the narrowest finite EA band for symmetric ramps at both OW edges.
    half = np.diff(cuts).min() / 2
    lo, hi = cuts[-2:]
    anchors = [*centers, lo - half, lo + half, hi - half, hi + half]
    values = [*reversed(colder), colder[0] if colder else ow, ow, ow, wmg]
    return round(float(np.interp(peak, anchors[-len(values):], values)), 1)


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
        cut = plot.CUTS[plot.LEVELS.index(level)]
        run = closed_run(polar < cut, floor, with_inner=True, with_fallback=True)
        if run is None:
            continue
        start, end, inner, nearest = run
        if inner is not None:
            floor = inner
            boundaries[level] = inner
        runs[level] = [(start, end)]
        if not np.array_equal(start, nearest[0]):
            runs[level].append(nearest)
    if not boundaries:
        return None

    # A small OW patch inside a failed convective wall cannot replace it.
    convective = any(level != "OW" and (end-start).min()*dr >= EYE[level][0]
                     for level, paths in runs.items() for start, end in paths)
    providers = {}
    for level, paths in runs.items():
        for start, end in paths:
            shape = _wall_geometry(start*dr, max_major=None)
            if shape is None:
                continue
            width = end-start
            i = int(width.argmin())
            chord = [i, float(start[i]*dr), float(end[i]*dr)]
            lower = np.all(end[width == width[i]] == polar.shape[1])
            providers.setdefault(level, []).append(
                _WallRun(start, float(width[i]*dr), chord, lower, shape[0]))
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
    best = best_rank = None
    # Coldest first, so ties retain the colder ring.
    for ring, boundary in boundaries.items():
        inner = boundary*dr
        shape = _wall_geometry(inner)
        if shape is None:
            continue
        major, minor, cv = shape
        widths = dict.fromkeys(EYE, 0.)
        attached = {}
        for level, candidates in providers.items():
            for provider in candidates:  # Widest first, then the inner wall.
                if np.count_nonzero(latest[bearings, provider.start] >= boundary) < 36:
                    attached[level] = provider
                    widths[level] = provider.width
                    break
        e_level, e = eye_number(widths)
        if e_level is None:
            continue
        # Gates and wall selection must never depend on interpolated/rounded E or EA.
        number = EYE[e_level][1]
        # OW includes warm cavities in its thickness. Do not fall back to
        # that thickness when the enclosing convective wall was rejected.
        if (ring == "OW" and e_level != "OW") or (e_level == "OW" and convective):
            continue
        lower_bounds = [level for level, provider in attached.items() if provider.lower_bound]
        inside = t[box][radius < inner[az]]
        if not np.isfinite(inside).any():
            continue
        peak = float(np.nanmax(inside))
        if require_warm and peak < -30.5:
            continue
        if major > 56:
            cold_wall = number >= 5 and minor/major >= .60 and cv <= .30
            thick_mg = (e_level == "MG" and widths.get("MG", 0) >= 42 and peak >= -30.5
                        and minor/major >= .65 and cv <= .25)
            if not (cold_wall or thick_mg):
                continue
        column = int(np.searchsorted(plot.CUTS, peak, side="right"))
        if 8-column >= len(EA[ring]):
            continue
        raw = EA[ring][8-column]
        if peak < -30.5:
            # A cloud-filled eye needs a substantial cold annulus on every bearing.
            outside = np.arange(polar.shape[1])*dr >= inner[:, None]
            breaks = outside & ~(polar <= -53.5)
            edge = np.where(breaks.any(axis=1), breaks.argmax(axis=1), polar.shape[1])*dr
            near, far = np.percentile(np.minimum(edge, 75), [10, 90])
            if (number < 5.5 and minor < 8) or (edge-inner).min() < 15 or near < .5*far:
                continue
        narrow = minor/major < 2/3
        cap = -.5 if narrow and number > 4.5 else 0 if major > 45 or narrow else 1
        adjusted = min(cap, raw)
        rank = (number + adjusted, adjusted)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            raw = _eye_adjustment(ring, peak)
            adjusted = min(cap, raw)
            best = dict(pattern="eye", E_level=e_level, E=e, widths_nmi=widths,
                        width_lower_bounds=lower_bounds,
                        ring=ring, eye_c=peak, eye_level=plot.LEVELS[column], raw_EA=raw,
                        major_nmi=major, minor_nmi=minor, ratio=minor/major,
                        cold_start_ok=number >= 5 and major <= 45 and not narrow,
                        EA=adjusted, CF=round(e + adjusted, 1))
            best["ruler"] = dict(inner_nmi=inner[::5].tolist(),
                                 chord_deg_nmi=attached[e_level].chord)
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
    for level in EMBC:
        cold = t < plot.CUTS[plot.LEVELS.index(level)]
        depth = float(distance[~cold].min(initial=limit)) if cold[tuple(mid)] else 0.
        depths[level] = depth
    selected, cf = _layer_number(depths, EMBC)
    ruler = {}
    if selected:
        outside = ~(t < plot.CUTS[plot.LEVELS.index(selected)])
        if depths[selected] == limit:
            ruler = field_edge(*mid, step)
        else:
            row, col = np.unravel_index(np.argmax(outside & (distance == depths[selected])), t.shape)
            ruler = edge_offset(col-mid[1], mid[0]-row, step)
    return dict(pattern="embc", depths_nmi=depths, level=selected, CF=cf, ruler=ruler,
                prerequisite="需满足 12h 前 FT ≥ 3.5，未核验")


def _shear_clouds(t, step, mask):
    cy, cx = np.array(t.shape)//2
    for runs in components(mask):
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
            yield d, area, peak, ruler


def shear(t, step):
    # Measure high grades against a contiguous LG core, never its warmer anvil.
    core = min(_shear_clouds(t, step, t <= -53.5), key=lambda cloud: cloud[0], default=None)
    if core and core[0] <= 45:
        d, _, _, ruler = core
        cf = round(float(np.interp(d, (-30, -10, 20, 40), (3.5, 3., 3., 2.5))), 1)
        return dict(pattern="shear", distance_nmi=d, CF=cf, ruler=ruler)

    clouds = list(_shear_clouds(t, step, t < -30.5))
    main = max((area for _, area, peak, _ in clouds if peak <= -53.5), default=0)
    for d, area, peak, ruler in sorted(clouds, key=lambda cloud: cloud[0]):
        if main >= 2500 and area < .2*main and peak > -53.5:
            continue
        if d <= 45:
            cf = 2.5
        elif d > 75 or peak > -48:
            cf = 1.
        else:
            mid = np.interp(-peak, (48., 63.5), (1.5, 2. if area >= 3000 else 1.5))
            cf = round(float(np.interp(d, (45, 60, 75), (2.5, mid, 1.))), 1)
        return dict(pattern="shear", distance_nmi=d, CF=cf, ruler=ruler)
    return dict(pattern="shear", distance_nmi=None, CF=None)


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
            value = round(float(np.interp(arc, ((90 + minimum)/2, minimum), (.5, 1.))), 1)
            if value <= best:
                continue
            if ruler is not None:
                hits = window[np.arange(angle, angle+arc) % 360]
                ruler["bf"] = dict(window_nmi=[start+1, start+window.shape[1]],
                                   radius_nmi=float(np.median(start+1+hits.argmax(axis=1))),
                                   start_deg=angle, end_deg=angle+arc)
            best = value
            if best == 1.:
                return best
    return best


def band_number(wraps):
    if wraps >= .20:
        return round(float(np.interp(wraps, (.225, .275, .34, .48, .68, .905, 1.18, 1.33),
                                     (1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5))), 1)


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
    theta = np.arange(0, np.log(outer/6)/plot.SPIRAL_PITCH, plot.SPIRAL_STEP)
    radius = outer*np.exp(-plot.SPIRAL_PITCH*theta)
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
                    hit_ang = az[hits]*plot.SPIRAL_STEP
                    csc_r = np.hypot(ox+edge*np.cos(hit_ang), oy+edge*np.sin(hit_ang))
                    csc_means = np.add.reduceat(csc_r, bounds[:-1])/counts
                    if csc_means[0]-csc_means[-1] < .45*drop:
                        continue
                angle = theta[a:b+1] + 2*p*plot.SPIRAL_STEP
                r = radius[a:b+1]
                winding = np.unwrap(np.arctan2(sign*oy+r*np.sin(angle), ox+r*np.cos(angle)))
                if np.any(np.diff(winding) < -1e-6) or winding[-1]-winding[0] < max(
                        np.deg2rad(72), .8*len(r)*plot.SPIRAL_STEP)-1e-9:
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
                best.update(wraps=wraps, band_cut=cut, cold_bonus=bonus,
                            CF=min(5., round(band_number(wraps)+bonus, 1)),
                            focus_offset_nmi=[ox, oy], rotation=ruler["rotation"], ruler=ruler)
                break
    return best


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
                    symmetry=float(1 - np.ptp(sectors)) if sectors.max() else 0.,
                    cdo_radius_nmi=float(np.sqrt(np.mean(radius**2))),
                    cdo_ratio=float(low/high) if high else 0.,
                    cdo_flatness=float(np.std(core)) if core.size else None)
    alternatives = report.get("auto_patterns", {})
    embedded = alternatives.get("embc", report)
    band = alternatives.get("fallback", report)
    features.update(auto_bf=embedded.get("auto_bf", 0.), wraps=band.get("wraps", 0.))
    return rules.pattern_features(features, report)


def measure(args, parser, interactive=False, *, downloaded=None):
    if args.local and any(grid_ir.is_grid(p) for p in args.local):
        if len(args.local) != 1:
            raise ValueError("网格红外请一次只传一个文件")
        target = None if args.utc in ("latest", "LOCAL") else rules.instant(args.utc)
        with grid_ir.open_grid(args.local[0], target) as scene:
            if args.utc == "LOCAL":
                return _measure(args, parser, interactive, scene=scene)
            if not (scene.time or target):
                raise ValueError("无法识别网格时间，请指定 --utc")
            observed = scene.time or target
            if target and not scene.multitime and getattr(args, "replay", None) is None:
                observed = target
            args.utc = rules.stamp(observed.isoformat())
            return _measure(args, parser, interactive, scene=scene)
    return _measure(args, parser, interactive, downloaded=downloaded)


def _measure(args, parser, interactive, *, downloaded=None, scene=None):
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
        segments = hsd.required_segments(*hsd.grid(center, extent, 1))
        if downloaded and segments == downloaded[0]:
            _, time, paths = downloaded
        else:
            time, paths = hsd.download(args.utc, args.band, segments, args.cache)
        if getattr(args, "live", False) and args.center_utc:
            hours = (time - rules.instant(args.center_utc)) / rules.HOUR
            if hours > 0:
                motion = center_fix.estimate_motion(center_fix.fix_history(args), time, center)
                center = args.center = center_fix.pass_center(center, motion, hours)
                required = hsd.required_segments(*hsd.grid(center, extent, 1))
                if required != segments:
                    segments = required
                    time, paths = hsd.download(time.isoformat(), args.band, segments, args.cache)
        utc = time.strftime("%Y-%m-%d %H:%M")
    if scene is not None:
        band = "IR"
        ascat = mw = vis = False
    else:
        frames = []
        for i, path in enumerate(paths):
            try:
                frames.append(hsd.read_hsd(path))
            except (OSError, EOFError, ValueError, struct.error):
                if args.local:
                    raise
                # A pre-existing cache entry may have been truncated externally.
                seg = None if "_S0101." in Path(path).name.upper() else segments[i]
                hsd.fetch(hsd.segment_url(time, args.band, seg), args.cache, refresh=True)
                frames.append(hsd.read_hsd(path))
        bands = {m["band_num"] for m, _ in frames}
        if len(bands) != 1:
            parser.error("不能混合通道")
        band = bands.pop()
    if cascade and scene is None:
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
    if scene is None and (band < 7 or (vis and band != 13)):
        parser.error("德法仅支持红外通道，--vis-fix 仅支持 B13")

    def sample_at(origin):
        coords = hsd.grid(origin, radius, step)
        return scene.sample(*coords) if scene is not None else hsd.sample(frames, *coords)

    t = sample_at(center)
    if not np.isfinite(t).any():
        if scene is not None:
            raise ValueError("网格窗口没有有效亮温")
        parser.error("窗口没有有效亮温")
    if mw and band != 13:
        parser.error("--mw-fix 仅支持 B13")

    def try_eye(field, origin, search, circular=False):
        points = find_eye(field, step, search, all_candidates=True, with_stage="detail")
        # Also accept a single center or a legacy (center, filled) result.
        if isinstance(points, tuple) and points:
            if np.isscalar(points[0]):
                points = (points, False)
            elif len(points) == 1:
                points = (points[0], False)
            points = (points,)
        for point, stage in points or ():
            if isinstance(stage, bool):
                stage = "filled" if stage else "lg"
            dy, dx = (point-np.array(field.shape)//2)*step*hsd.NMI_KM
            if not circular or np.hypot(dx, dy) <= search*hsd.NMI_KM:
                candidate = hsd.xy_to_latlon(dx, -dy, *origin)
                check = sample_at(candidate)
                result = _valid_eye(check, step, stage)
                if result is not None:
                    return result, candidate, check
        return None, origin, field

    def sample_target(target):
        if (not args.local or vis or ascat) and not any(m.get("total_segments") == 1 for m, _ in frames):
            required = hsd.required_segments(*hsd.grid(target, radius+15, 1))
            for seg in required:
                if seg not in segments:
                    path = hsd.fetch(hsd.segment_url(time, band, seg), args.cache)
                    frames.append(hsd.read_hsd(path))
                    paths.append(path)
                    segments.append(seg)
        field = sample_at(target)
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
                rows = center_fix.fix_history(args)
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
    ascat_checked = False
    if cascade and ascat and not report:
        rows, ft, rejection = center_fix.ascat_guard(args, time, rows)
        ascat_checked = True
        if rejection:
            diagnostics["ascat_fix"] = rejection
            order.remove("ascat_fix")
        elif ft is not None and 3.0 < ft <= center_fix.ASCAT_MAX_FT:
            order.reverse()
    if vis:
        order.append("vis_fix")

    mw_info = None
    for key in order:
        # A provisional microwave hit still short-circuits a later ASCAT pass.
        cross_check = key == "vis_fix" and mw_info is not None
        if skipped and not cross_check:
            diagnostics[key] = dict(used=False, reason=skipped)
            continue
        panel = None if getattr(args, "no_panel", False) else {}
        if key == "ascat_fix":
            info = center_fix.ascat_fix(args, utc, rows, panel, checked=ascat_checked)
            sensor = "ascat_llcc"
        elif key == "mw_fix":
            info = center_fix.microwave_fix(args, utc, panel)
            sensor = "mw_archer"
        else:
            sensor = "vis_cloud_motion"
            if time.minute % 10 or time.second or time.microsecond:
                info = dict(used=False, reason="unaligned_time")
            else:
                info = center_fix.vis_fix(args, utc, frames, panel)
        diagnostics[key] = info
        if not info["used"]:
            continue
        if cross_check:
            if info.get("confidence") != "high":
                info.update(used=False, reason="requires_high_confidence")
                continue
            offset = hsd.local_xy(*info["raw_center"], *mw_info["advected_center"])
            info["separation_km"] = float(np.hypot(*offset))
            override_reason = center_fix.vis_override_reason(mw_info, info["separation_km"])
            if not override_reason:
                info.update(used=False, reason="insufficient_separation")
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
        if (key == "mw_fix" and report is None and "vis_fix" in order
                and info.get("ring_detected") is False and info.get("confidence") == "medium"):
            mw_info = info
        if cross_check:
            info.update(arbitration=override_reason, dt_hours=0.)
            mw_info.update(used=False, reason="overridden_by_high_confidence_vis")
            diagnostics.pop("_panel", None)
        source = sensor
        if panel:
            diagnostics["_panel"] = panel
        skipped = "microwave_fix" if key == "mw_fix" else key

    if report is None and check_eye:
        # Only a fixed center may use a cloud-filled eye below the B wall threshold.
        report = eye(t, step)
    if diagnostics and source == "initial_guess":
        print("辅助定心未采用，保留初猜中心，详见 JSON 中的 reason", file=sys.stderr)
    if report is None and args.pattern == "eye":
        parser.error("未找到合格闭合眼")
    report = classify(t, step, center[0], args.pattern, allowed, getattr(args, "no_bf", False),
                      report, allow_eye)
    if band == 13 or scene is not None:
        report["structure"] = structure(t, step, report)
    if scene is not None:
        report["vis_fix"] = dict(used=False, reason="gridded_ir")
        report["ir_channel"] = scene.channel
    if not args.storm:
        report.pop("auto_patterns", None)
        if allowed and report["pattern"] == "embc":
            report["prerequisite"] = "已通过 12h 历史核验"
    report.update(diagnostics, center_source=source)
    stamp = utc.replace(":", "").replace(" ", "_").replace("-", "")
    folder = (PLOTS / args.storm if args.storm
              else base / ("出图" if interactive else "出图/测试"))
    if (interactive or args.storm) and utc != "LOCAL":
        stamp = rules.instant(utc).strftime("%Y%m%d_%H%M")
    prefix = f"{args.storm}_" if args.storm else ""
    label = "IR" if scene is not None else f"B{band:02}"
    path = args.output or folder / f"{prefix}{stamp}_{label}_BD.png"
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
    for key in ("ascat_fix", "mw_fix", "vis_fix", "input_center", "image_utc", "ir_channel",
                "track_wind_kt", "track_source", *rules.GEOMETRY):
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


def missing_slots(rows, start, now, margin=1.5 * rules.HOUR):
    if now - start <= rules.MAX_GAP_H * rules.HOUR:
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
    number = hsd.normalize_storm_number(token)
    try:
        if number is None or Path(token).is_file():
            return {}
        return {rules.instant(p["utc"]): [p["lat"], p["lon"]]
                for p in hsd.online_track(number)["points"]}
    except (OSError, HTTPException, ValueError, KeyError):
        return {}


def catchup(args, parser, current):
    now = rules.instant(current["utc"])
    _, rows = rules.load_history(args.storm, args.history_file)
    tracking = getattr(args, "track", False) or getattr(args, "watch", None) is not None
    if tracking:
        rows = [row for row in rows if not row.get("seeded")]
    anchor = center_fix.last_fix(rows, now)
    fills, images = [], {}
    if not anchor:
        return fills, images
    start = rules.instant(anchor["utc"])
    slots = list(missing_slots(rows, start, now, timedelta(0) if tracking else 1.5*rules.HOUR))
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
        if tracking or getattr(args, "official", False):
            align_slot(frame, slot, options)
        fills.append(dict(frame_inputs(frame), ci_rule=args.ci_rule))
        if getattr(args, "no_land_rule", False):
            fills[-1]["no_land_rule"] = True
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


def _dense_interval(step):
    ticks = round(step * 6)
    if ticks < 1 or abs(step - ticks / 6) >= 1e-3:
        raise ValueError("--step 小于 6 小时时须为 10 分钟的正整数倍")
    return timedelta(minutes=10 * ticks)


def _dense_replay_points(eligible, step, *, gridded=False):
    def visible(time, lat, lon):
        if gridded:
            return abs(lat) <= 70 and not hsd.uses_hsd(time, lat, lon)
        return hsd.on_disk(lat, lon)

    interval = _dense_interval(step)
    tick = timedelta(minutes=10)
    first = eligible[0][0]
    origin = first.replace(hour=0, minute=0, second=0, microsecond=0)
    if timedelta(days=1) % interval:
        origin = first + (origin - first) % tick

    selected = []
    for i, (t0, p0) in enumerate(eligible):
        # Start each segment at the next grid slot, keeping the same phase across gaps.
        slot = t0 + (origin - t0) % interval
        if slot == t0:
            if visible(t0, p0["lat"], p0["lon"]):
                selected.append(p0)
            slot += interval
        if i + 1 == len(eligible):
            break
        t1, p1 = eligible[i + 1]
        if t1 - t0 > 24 * rules.HOUR:
            continue
        while slot < t1:
            fraction = (slot - t0) / (t1 - t0)
            lat, lon = interpolate_center([p0["lat"], p0["lon"]], [p1["lat"], p1["lon"]], fraction)
            if visible(slot, lat, lon):
                point = hsd.track_point(slot, lat, lon, wind=None)
                a, b = p0.get("wind_kt"), p1.get("wind_kt")
                if a and b:
                    point["seed_wind_kt"] = a + (b - a) * fraction
                elif a or b:
                    point["seed_wind_kt"] = a or b
                selected.append(point)
            slot += interval
    return selected


def replay_points(track, step=6., start=None, end=None):
    lower = rules.instant(start) if start else None
    upper = rules.instant(end) if end else None
    if lower and upper and lower > upper:
        raise ValueError("--start 不能晚于 --end")
    # Keep the original HSD grid phase, bracketing fixes and start/end rules
    # independent of any additional historical or off-disk observations.
    selected = _select_points(track, step, lower, upper)
    candidates = [p for p in track["points"] if
                  hsd.GRID_START <= (t := rules.instant(p["utc"])) and abs(p["lat"]) <= 70
                  and not hsd.uses_hsd(t, p["lat"], p["lon"])]
    if not candidates:
        return selected
    if step % 3:
        if not selected and any((not lower or rules.instant(p["utc"]) >= lower)
                                and (not upper or rules.instant(p["utc"]) <= upper) for p in candidates):
            raise ValueError("古早或圆盘外复盘的 --step 须为 3 小时的正整数倍")
        return selected
    extra = _select_points(track, step, lower, upper, gridded=True)
    return sorted(selected + extra, key=lambda p: rules.instant(p["utc"]))


def _select_points(track, step, lower, upper, *, gridded=False):
    operational = hsd.GRID_START if gridded else hsd.HSD_START
    points = track["points"]
    if step < 6:
        # Keep the original grid phase and both bracketing fixes, even off disk.
        selected = []
        for valid, segment in groupby(points, lambda p: tropical_point(p, track["source"])):
            if not valid:
                continue
            anchors = [(rules.instant(p["utc"]), p) for p in segment]
            anchors = [(time, p) for time, p in anchors if time >= operational]
            if anchors:
                selected.extend(_dense_replay_points(anchors, step, gridded=gridded))
        return [p for p in selected if (not lower or rules.instant(p["utc"]) >= lower)
                and (not upper or rules.instant(p["utc"]) <= upper)]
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
        if time < operational or (lower and time < lower):
            continue
        if gridded:
            if abs(point["lat"]) > 70 or hsd.uses_hsd(time, point["lat"], point["lon"]):
                continue
        elif not hsd.on_disk(point["lat"], point["lon"]):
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
    return [min((i/10 for i in range(10, 81)), key=lambda ci: abs(rules.table_value(table, ci)-wind))]


def align_slot(report, slot, args):
    if rules.instant(report["utc"]) != slot:
        report["image_utc"] = rules.stamp(report["utc"])
        # A nearby scan can already have a separate dense archive image.
        if not args.output:
            name = f"{args.storm}_{slot:%Y%m%d_%H%M}_B{args.band:02}_BD.png"
            report["png"] = str(PLOTS / args.storm / name)
    report["utc"] = rules.stamp(slot.isoformat())


def measure_replay(args, parser, target):
    if getattr(args, "replay", None) is not None and not hsd.uses_hsd(target, *args.center):
        args.local = [hsd.grid_path(target, args.center, args.cache)]
        args.utc = rules.stamp(target.isoformat())
        return measure(args, parser)
    for time in hsd.nearby_times(target):
        args.utc = rules.stamp(time.isoformat())
        try:
            return measure(args, parser)
        except HTTPError as exc:
            if exc.code not in (403, 404):
                raise
    return None, None


def redraw_timeline(storm):
    """Read the committed archive without replaying measurements or rewriting history."""
    _, rows = rules.load_history(storm)
    if sum(not row.get("seeded") and row.get("CI") is not None for row in rows) < 2:
        return None
    path = PLOTS / storm / f"{storm}_强度曲线.png"
    plot.render_timeline(path, storm, rows)
    return path


def replay(args, parser, track):
    points = replay_points(track, args.step, args.start, args.end)
    total = len(points)
    summary = dict(source=track["source"], storm=args.storm, total_frames=total,
                   processed_frames=0, skipped_frames=0, failed_frames=0, last_frame=None)
    _, rows = rules.load_history(args.storm, args.history_file, reset=args.init)
    completed = [rules.instant(row["utc"]) for row in rows if not row.get("seeded")]
    dense = args.step < 6
    margin = _dense_interval(args.step) / 2 if dense else 1.5 * rules.HOUR
    with ExitStack() as stack:
        directory = None
        # Keep the old archive intact until the first successful measurement.
        # Read-only replays keep using the private history for every frame.
        if args.dry_run or args.history_file or args.init:
            scratch = Path(stack.enter_context(TemporaryDirectory()))
            history = scratch / (args.storm + ".json")
            history.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
            if args.dry_run or args.history_file:
                directory = scratch
        for index, point in enumerate(points, 1):
            target = rules.instant(point["utc"])
            progress = f"[{index}/{total}]"
            distances = (abs(time-target) for time in completed)
            if not args.init and any(d < margin if dense else d <= margin for d in distances):
                summary["skipped_frames"] += 1
                print(f"{progress} 跳过已完成 {point['utc']}", file=sys.stderr)
                continue
            frame = argparse.Namespace(**vars(args))
            frame.center = [point["lat"], point["lon"]]
            if args.output and total > 1:
                frame.output = args.output.with_name(f"{args.output.stem}_{target:%Y%m%d_%H%M}{args.output.suffix}")
            if summary["processed_frames"]:
                frame.init, frame.seed = False, None
            if directory or frame.init:
                frame.history_file = history
            wind = point.get("wind_kt")
            seed_wind = wind if wind is not None else point.get("seed_wind_kt")
            auto_seed = (not rows and not summary["processed_frames"] and not frame.init
                         and frame.seed is None and seed_wind is not None and seed_wind >= 35)
            if auto_seed:
                frame.seed = replay_seed(track["source"], seed_wind)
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
            if auto_seed and rules.can_cold_start({**vars(frame), **report}):
                frame.seed = None
            if directory or frame.init:
                frame.history_file, frame.dry_run = None, False
            # JMA uses zero for TD fixes without a wind estimate.
            if wind is not None and wind > 0:
                report.update(track_wind_kt=wind, track_source=track["source"])
            finish_frame(frame, parser, report, field, directory, reset_history=frame.init,
                         update_timeline=False)
            summary["processed_frames"] += 1
            last = {key: report[key] for key in ("FT", "CI", "pattern", "png")}
            last["center_source"] = report.get("center_source", "initial_guess")
            last["utc"] = rules.stamp(report["utc"])
            summary["last_frame"] = last
            print(f"{progress} {last['utc']} -> {last['FT']}/{last['CI']} "
                  f"({last['pattern']}, {last['center_source']})", file=sys.stderr)
    if not args.dry_run and not args.history_file:
        timeline = redraw_timeline(args.storm)
        if timeline:
            summary["timeline_png"] = str(timeline)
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


def active_storm_id(fix):
    year = fix.get("season", fix["utc"][:4])
    code = str(fix["id"]).upper()
    source = fix["source"].upper()
    name = hsd.storm_name(fix.get("name") or "")
    parsed = hsd.normalize_storm_number(code, source=source, year=year)
    if source == "JMA" and not name and not parsed:
        # Unnumbered depressions can reuse the same TD code in different years.
        return f"JMA-{year}-{code}"
    number = parsed.code if parsed else code
    aliases = parsed.aliases if parsed else {code}
    suggested = number + (f"-{name}" if name else "")
    existing = sorted(p.stem for p in rules.RECORDS.glob("*.json") if p.is_file())
    for storm in existing:
        if storm.partition("-")[0].upper() in aliases:
            return storm
    if name:
        for storm in existing:
            if (storm.casefold().endswith("-" + name.casefold())
                    and not re.match(r"(?:JMA|JTWC)-\d{4}-", storm, re.I)):
                return storm
    return suggested


def needs_catchup(last, target):
    return last is not None and rules.MAX_GAP_H*rules.HOUR < target-last <= 48*rules.HOUR


def active_options(fix, storm):
    time = rules.instant(fix["utc"])
    slot = time.replace(hour=time.hour // 6 * 6, minute=0, second=0, microsecond=0)
    utc = rules.stamp(slot.isoformat())
    _, rows = rules.load_history(storm)
    times = [rules.instant(r["utc"]) for r in rows if not r.get("seeded")]
    last = max(times, default=None)
    saved = any(abs(t-slot) <= .5*rules.HOUR for t in times)
    status = f"最新实测 {rules.stamp(last.isoformat())}" if last else "尚未建档"
    print(f"{status}，当前整点 {utc}（{'已在档' if saved else '未归档'}）")
    options = shlex.split(input("[回车] 实况归档 / w [分钟] 前台盯盘（默认 30） / "
                                "s 整点归档 / r 重算整点 / l 只读速览（可附加规则或定心参数）："))
    choice = ""
    if options and options[0].lower() in ("w", "s", "r", "l"):
        choice = options.pop(0).lower()
    if choice == "l":
        return ["--live", "--center-utc", fix["utc"], *options]
    if choice == "w":
        minutes = options.pop(0) if options and not options[0].startswith("--") else "30"
        return ["--watch", minutes, "--center-utc", fix["utc"], *options]
    if choice == "s" and saved:
        print(f"{utc} 已在档，输入 r 可重算", file=sys.stderr)
        return None
    if (needs_catchup(last, slot if choice else time)
            and not any(f in options for f in ("--no-catchup", "--init", "--catchup"))):
        options.append("--catchup")
    if not choice:
        return ["--track", "--center-utc", fix["utc"], *options]
    return ["--utc", utc, *options]


FIX_FLAGS = ("--auto-fix", "--no-auto-fix", "--ascat-fix", "--mw-fix", "--vis-fix")


def interactive_args(entry, tracks=None, selected=None):
    if not entry.strip():
        return None
    if entry == "4":
        return ["--rename", input("旧风暴 ID：").strip(), input("新风暴 ID：").strip()]
    if entry == "3":
        value = input("JMA / JTWC / NHC 编号或本地路径文件：").strip()
        if not Path(value).is_file():
            value = " ".join(split_dragged_paths(value))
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
        print("0 手填无编号扰动初猜")
        for i, fix in enumerate(live["storms"], 1):
            print(i, fix["source"], fix["id"], fix["name"], fix["utc"], fix["center"])
        choice = int(input("选择序号："))
        if choice == 0:
            fields = input("初猜纬度 经度 [UTC]（默认当前 UTC）：").split()
            if len(fields) not in (2, 3):
                raise ValueError("请填写纬度、经度和可选的 UTC")
            center = list(map(float, fields[:2]))
            if not (-90 <= center[0] <= 90 and -180 <= center[1] <= 180 and hsd.on_disk(*center)):
                raise ValueError("请检查经纬度，初猜须在葵花圆盘内")
            when = rules.instant(fields[2]) if len(fields) == 3 else datetime.now(timezone.utc)
            fix = dict(source="manual", id="", utc=rules.stamp(when.isoformat()), center=center)
        elif 1 <= choice <= len(live["storms"]):
            fix = live["storms"][choice-1]
            storm = active_storm_id(fix)
        else:
            raise ValueError("序号超出范围")
        if selected is not None:
            selected.update(fix)
        args.extend(["--center", *map(str, fix["center"])])
    else:
        if entry != "2":
            args.extend(["--local", *split_dragged_paths(entry)])
        fields = input("UTC 纬度 经度（网格红外可只填纬度 经度）：").split()
        if entry != "2" and len(fields) == 2:
            fields.insert(0, "latest")
        utc, lat, lon = fields
        args.extend(["--utc", utc, "--center", lat, lon])
    if entry == "1" and not storm:
        storm = input("自定义风暴 ID（必填）：").strip()
        if not storm:
            raise ValueError("无编号扰动需自定义风暴 ID")
    else:
        storm = input(f"风暴 ID（回车使用 {storm or '单帧模式'}）：").strip() or storm
    if storm:
        args.extend(["--storm", storm])
    if entry == "1":
        options = active_options(fix, storm)
        if options is None:
            return None
        args.extend(options)
    elif storm:
        prompt = "可选规则参数（如 --manual-dt 4.5）："
        if not (rules.RECORDS / f"{storm}.json").exists():
            prompt = "首次建档规则参数（初生扰动直接回车，清晰成眼台风自动冷启动，其余半途起报输 --seed，也可指定 --seed 4.5 5.0）："
        elif entry == "2":
            now = datetime.now(timezone.utc) if utc == "latest" else rules.instant(utc)
            try:
                _, rows = rules.load_history(storm)
            except json.JSONDecodeError:
                rows = []
            anchor = center_fix.last_fix(rows, now)
            if anchor and now - rules.instant(anchor["utc"]) > rules.MAX_GAP_H * rules.HOUR:
                prompt = f"检测到距上次定位已超 {rules.MAX_GAP_H:g}h，可选规则参数（加 --catchup 自动补齐中间整点）："
        args.extend(shlex.split(input(prompt[:-1] + "，CCC 自动判断，可用 --ccc 或 --no-ccc 覆写，默认自动定心，可加 --no-auto-fix 或指定 --ascat-fix、--mw-fix、--vis-fix：")))
    default_fix = entry != "1" or any(mode in args for mode in ("--live", "--track", "--watch"))
    if default_fix and not any(flag in args for flag in FIX_FLAGS):
        args.append("--auto-fix")
    return args


def latest_advisory(storm, selected):
    """Keep following the selected feed ID even if the archive has a custom name."""
    if selected and selected["source"] == "manual":
        return None

    def identity(fix):
        parsed = hsd.active_number(fix["source"], fix["id"], rules.instant(fix["utc"]))
        return fix["source"], parsed[:3] if parsed else fix["id"]

    try:
        matches = []
        for fix in hsd.active_storms()["storms"]:
            if selected:
                match = identity(fix) == identity(selected)
            else:
                token = storm.partition("-")[0].upper()
                number = hsd.active_number(fix["source"], fix["id"], rules.instant(fix["utc"]))
                match = (token == str(fix["id"]).upper() or (number and token in number.aliases)
                         or active_storm_id(fix).casefold() == storm.casefold())
            if match:
                matches.append(fix)
        return center_fix.last_fix(matches, datetime.max.replace(tzinfo=timezone.utc))
    except Exception:
        # A missing, malformed or unreachable feed must not interrupt tracking.
        return None


def tracking_anchor(args, advisory, rows):
    limit = datetime.max.replace(tzinfo=timezone.utc)
    local = center_fix.last_fix(center_fix.measured_rows(rows), limit)
    explicit = dict(center=args.center, utc=args.center_utc) if args.center else None
    anchors = [r for r in (explicit, advisory, local) if r]
    if anchors:
        return max(anchors, key=lambda r: rules.instant(r["utc"]))
    # An unrefined prior guess can locate the scan but never supplies velocity.
    return center_fix.last_fix((r for r in rows if not r.get("seeded")), limit)


def track_frame(args, parser):
    """Resolve one available scan before invoking any objective center fixes."""
    advisory = latest_advisory(args.storm, args.selected)
    anchor = tracking_anchor(args, advisory, center_fix.fix_history(args))
    if not anchor:
        if args.watch is not None:
            return None
        parser.error("没有可用定位，请指定 --center 和 --center-utc")

    extent = 150 + (0 if args.no_auto_eye else args.search)
    segments = hsd.required_segments(*hsd.grid(anchor["center"], extent, 1))
    try:
        when, paths = hsd.download("latest", 13, segments, args.cache)
    except (OSError, HTTPException) as exc:
        if args.watch is None or isinstance(exc, PermissionError):
            raise
        print(f"影像暂不可用，稍后重试：{exc}", file=sys.stderr)
        return None
    utc = rules.stamp(when.isoformat())
    # Another invocation may have finished while the segments were downloading.
    rows = center_fix.fix_history(args)
    times = {rules.instant(r["utc"]) for r in rows if not r.get("seeded")}
    last = max(times, default=None)
    if args.watch is not None and last and (when-last).total_seconds() < args.watch*60:
        return None
    if when in times:
        print(f"{args.storm} {utc} 已在档，跳过", file=sys.stderr)
        return dict(storm=args.storm, utc=utc, skipped=True)

    frame = argparse.Namespace(**vars(args))
    frame.utc = utc
    anchor = tracking_anchor(args, advisory, rows) or anchor
    frame.center = anchor["center"]
    hours = (when-rules.instant(anchor["utc"]))/rules.HOUR
    if hours > 0:
        motion = center_fix.estimate_motion(rows, when, frame.center)
        frame.center = center_fix.pass_center(frame.center, motion, hours)
    # The scan, not the menu's advisory time, determines the final gap.
    frame.catchup = not (args.no_catchup or args.init) and needs_catchup(last, when)
    report, field = measure(frame, parser, downloaded=(segments, when, paths))
    finish_frame(frame, parser, report, field)
    return report


def watch(args, parser, *, sleep=None, max_cycles=None):
    sleep = sleep or time.sleep
    archived = cycles = 0
    try:
        while max_cycles is None or cycles < max_cycles:
            cycles += 1
            try:
                report = track_frame(args, parser)
            except (URLError, HTTPException, ConnectionError, TimeoutError, EOFError, struct.error) as exc:
                print(f"影像暂不可用，稍后重试：{exc}", file=sys.stderr)
                report = None
            delay = 60
            if report:
                archived += 1 + len(report.get("backfilled", []))
                args.init, args.seed = False, None
                if args.selected or args.print_bulletin:
                    print(report["bulletin"], file=sys.stderr)
                print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
                # Avoid fetching every intermediate scan while the next one
                # cannot be due yet. Poll once a minute during distribution lag.
                age = (datetime.now(timezone.utc)-rules.instant(report["utc"])).total_seconds()
                delay = max(60, args.watch*60 - max(0, age))
            if max_cycles is None or cycles < max_cycles:
                sleep(delay)
    except KeyboardInterrupt:
        print(f"已停止盯盘，本次已归档 {archived} 帧", file=sys.stderr)
    return 0


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utc", default="latest")
    parser.add_argument("--center-utc", help="初猜位置对应的 UTC")
    parser.add_argument("--live", action="store_true", help="只读速览最新影像")
    parser.add_argument("--track", action="store_true", help="归档最新 B13 实况")
    parser.add_argument("--watch", nargs="?", const=30, type=int, metavar="MINUTES",
                        help="前台持续归档，间隔为 10 分钟的正整数倍（默认 30）")
    parser.add_argument("--rename", nargs=2, metavar=("旧ID", "新ID"))
    parser.add_argument("--center", nargs=2, type=float)
    parser.add_argument("--interactive", help="1 查询活跃风暴，2 指定历史单帧，3 历史台风全自动复盘，"
                        "4 风暴档案改名，或传入葵花分段或网格红外文件")
    parser.add_argument("--replay", help="历史风暴编号或路径文件")
    parser.add_argument("--timeline", metavar="ID", help="从正式档案离线重画强度曲线")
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
    parser.add_argument("--bf", type=float, choices=rules.BF_VALUES)
    parser.add_argument("--no-bf", action="store_true", help="关闭自动外带测量")
    parser.add_argument("--manual-dt", type=rules.grade)
    parser.add_argument("--ci-rule", choices=["beven", "1984"], default="beven")
    parser.add_argument("--no-land-rule", action="store_true", help="关闭陆上衰减规则，按纯海面规则计算")
    parser.add_argument("--history-file", type=Path)
    ccc = parser.add_mutually_exclusive_group()
    ccc.add_argument("--ccc", action="store_true", help="强制进入 CCC")
    ccc.add_argument("--no-ccc", action="store_true", help="禁止本帧自动进入 CCC")
    for name in ("unclear-dt", "allow-ri", "init", "dry-run"):
        parser.add_argument("--" + name, action="store_true")
    parser.add_argument("--band", type=int, choices=range(7, 17), default=13)
    parser.add_argument("--local", type=Path, nargs="+")
    parser.add_argument("--cache", type=Path, default=base / "缓存")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pattern", choices=["auto", "eye", "embc", "curved", "shear"], default="auto")
    parser.add_argument("--no-auto-eye", action="store_true")
    parser.add_argument("--search", type=float, default=45, help="搜眼半宽 nmi")

    tracks = {}

    def parse_args(options=None):
        args = parser.parse_args(options)
        tracking = args.track or args.watch is not None
        if args.watch is not None and (args.watch <= 0 or args.watch % 10):
            parser.error("--watch 间隔须为 10 分钟的正整数倍")
        if tracking:
            if (not args.storm or (args.track and args.watch is not None) or args.live
                    or args.local or args.rename or args.replay is not None or args.timeline is not None
                    or args.interactive is not None):
                parser.error("--track、--watch 需要 --storm，且与其他任务模式互斥")
            if args.band != 13 or args.dry_run or args.history_file or args.output:
                parser.error("--track、--watch 仅支持 B13 正式归档，不能试算、读取外部历史或自定输出")
            if not 0 <= args.search <= 100:
                parser.error("搜眼范围须为 0–100 nmi")
            if args.center and not (-90 <= args.center[0] <= 90 and -180 <= args.center[1] <= 180):
                parser.error("请检查初猜经纬度")
            if bool(args.center) != bool(args.center_utc):
                parser.error("实况初猜需同时给出 --center 和 --center-utc")
            args.utc = "latest"
        if args.timeline is not None and (args.interactive is not None or args.replay is not None
                or args.rename or args.live or args.catchup or args.local or args.dry_run or args.history_file):
            parser.error("--timeline 仅用于单独重画正式档案")
        if args.interactive is not None and (args.live or args.rename):
            parser.error("请在交互菜单中选择速览或改名，或单独使用 --live 或 --rename")
        if args.rename and (args.replay is not None or args.live or args.local or args.catchup):
            parser.error("--rename 不能与 --replay、--live、--local 或 --catchup 同用")
        if args.live:
            if not args.storm or args.replay is not None or args.local or args.catchup or args.init:
                parser.error("--live 需要 --storm，不能与 --replay、--local、--catchup 或 --init 同用")
            args.utc, args.dry_run = "latest", True
        if tracking or args.live:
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
        if args.local and not any(grid_ir.is_grid(p) for p in args.local):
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
    if args.timeline is not None:
        path = redraw_timeline(args.timeline)
        if not path:
            parser.error("档案至少需要两帧含 CI 的实测记录")
        print(json.dumps(dict(timeline_png=str(path)), ensure_ascii=False))
        if args.preview:
            open_preview(str(path))
        return
    interactive = args.interactive is not None
    active = args.interactive == "1"
    preview = args.preview
    selected = {}
    if interactive:
        with redirect_stdout(sys.stderr):
            options = interactive_args(args.interactive, tracks, selected)
        if options is None:
            return
        if args.no_catchup:
            options.append("--no-catchup")
        if args.no_land_rule:
            options.append("--no-land-rule")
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
    args.selected = selected
    if args.watch is not None:
        return watch(args, parser)
    if args.track:
        report = track_frame(args, parser)
        if not report.get("skipped"):
            if interactive or args.print_bulletin:
                print(report["bulletin"], file=sys.stderr)
            if preview or args.preview:
                open_preview(report["png"])
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.replay is not None:
        summary = replay(args, parser, tracks[args.replay])
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        if (preview or args.preview) and summary["last_frame"]:
            open_preview(summary["last_frame"]["png"])
        return
    if args.live:
        rows = center_fix.fix_history(args)
        if not args.center:
            anchor = center_fix.last_fix(center_fix.measured_rows(rows), datetime.now(timezone.utc))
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
    local_hsd = args.local and not any(grid_ir.is_grid(p) for p in args.local)
    local_unarchived = args.local and (args.utc == "LOCAL" or local_hsd)
    if args.auto_fix and args.storm and local_unarchived and local_time(args.utc) is None:
        print("本地帧缺少完整 UTC，仅生成单帧图，不写入历史", file=sys.stderr)
        args.storm = None
    if args.storm and ((local_hsd and args.utc == "latest") or (args.local and args.utc == "LOCAL")):
        parser.error("本地文件写入历史须指定 --utc")
    if not (-90 <= args.center[0] <= 90 and -180 <= args.center[1] <= 180 and 0 <= args.search <= 100):
        parser.error("请检查经纬度及搜眼范围 (0–100 nmi)")
    if args.official:
        slot = rules.instant(args.utc)
        report, t = measure_replay(args, parser, slot)
        if report is None:
            raise FileNotFoundError("整点及邻近影像均缺帧")
        align_slot(report, slot, args)
    else:
        report, t = measure(args, parser, interactive)
    if report is None:
        return
    finish_frame(args, parser, report, t)
    if interactive or args.print_bulletin:
        print(report["bulletin"], file=sys.stderr)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if preview:
        open_preview(report["png"])


def finish_frame(args, parser, report, t, directory=None, *, reset_history=False, update_timeline=True):
    panel = report.pop("_panel", None)
    if args.storm:
        inputs = {k: vars(args)[k] for k in ("bf", "manual_dt",
                  "unclear_dt", "ccc", "no_ccc", "allow_ri", "init", "ci_rule")}
        inputs.update(frame_inputs(report))
        if getattr(args, "no_land_rule", False):
            inputs["no_land_rule"] = True
        fills, images = catchup(args, parser, report) if args.catchup else ([], {})

        def draw_fill(row):
            frame, field = images[row["utc"]]
            apply_row(frame, row, args.storm)
            plot.render(Path(frame["png"]), field, frame["center"], .5, frame)

        row = rules.record(args.storm, inputs, seed=args.seed, dry_run=args.dry_run, directory=directory,
                           history_file=args.history_file, backfills=fills, on_backfill=draw_fill,
                           reset_history=reset_history)
        apply_row(report, row, args.storm)
        if args.catchup:
            report["backfilled"] = [rules.stamp(item["utc"]) for item in fills]
        if update_timeline and not (args.dry_run or args.history_file or directory):
            timeline = redraw_timeline(args.storm)
            if timeline:
                report["timeline_png"] = str(timeline)
    else:
        report["bulletin"] = rules.format_bulletin(report)
    path = Path(report["png"])
    if panel and not args.no_panel:
        report["_panel"] = panel
    del panel
    try:
        plot.render(path, t, report["center"], .5, report)
    finally:
        report.pop("_panel", None)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, EOFError, struct.error) as exc:
        raise SystemExit(f"分析失败：{exc}") from exc
