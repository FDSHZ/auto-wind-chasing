"""Motion, polar overpass fixes and low-cloud tracking for B13 analysis."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from functools import partial
from http.client import HTTPException
from pathlib import Path
import struct
import sys
from threading import Lock
from time import monotonic
from types import SimpleNamespace

import numpy as np

import ascat_nrt
from circulation_center import solve_center
import dvorak_rules as rules
import hsd_inputs as hsd


def measured_rows(rows):
    for row in rows:
        source = row.get("center_source") or row.get("inputs", {}).get("center_source")
        if row.get("seeded") or row.get("interpolated") or source == "initial_guess":
            continue
        if not row.get("backfilled") or source == "ir_eye":
            yield row


def last_fix(rows, now):
    def valid(row):
        center = row.get("center")
        return (isinstance(center, (list, tuple)) and len(center) == 2
                and all(type(v) in (int, float) and abs(v) <= limit
                        for v, limit in zip(center, (90, 180))))

    return max((row for row in rows if valid(row) and rules.instant(row["utc"]) < now),
               key=lambda row: rules.instant(row["utc"]), default=None)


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
        x, y = hsd.local_xy(*latest["center"], *previous["center"])
    else:
        hours = (now-time)/rules.HOUR
        if hours < 1.5:
            return None
        x, y = hsd.local_xy(*guess_center, *latest["center"])
    speed = np.hypot(x, y)/hours
    if not np.isfinite(speed):
        return None
    scale = 1/(hours*max(1., speed/65))
    return float(x*scale), float(y*scale)


def pass_center(center, motion, hours):
    if motion is None or not hours:
        return center
    return list(map(float, hsd.xy_to_latlon(motion[0]*hours, motion[1]*hours, *center)))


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
    x, y = hsd.local_xy(*anchor["center"], *raw)
    speed = np.hypot(x, y)/abs(hours)
    factor = -dt/hours * (65/speed if speed > 65 else 1.)
    result.update(anchor_utc=anchor["utc"], speed_kmh=float(min(speed, 65)),
                  motion="capped" if speed > 65 else "history",
                  advected_center=list(map(float, hsd.xy_to_latlon(x*factor, y*factor, *raw))))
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
            _PPS_CACHE[email] = monotonic() + 900, listings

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
    for name in ("low_band_used", "tilt_km"):
        if hasattr(fix, name):
            result[name] = getattr(fix, name)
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


def vis_override_reason(mw, separation_km):
    offset_limit_km = 30.  # Close to the 15 nmi eye search radius.
    if separation_km >= offset_limit_km:
        return "center_separation"
    if abs(mw.get("dt_hours") or 0) >= 3:
        return "overpass_time_gap"
    if (mw.get("tilt_km") or 0) >= offset_limit_km:
        return "microwave_tilt"
    return None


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
    coords = hsd.grid(args.center, 108*VIS_STEP/hsd.NMI_KM, VIS_STEP/hsd.NMI_KM)
    segments = hsd.required_segments(*coords)
    signal_band = 4 if day else 7
    now = rules.instant(utc)
    slots = [(minutes, now-timedelta(minutes=minutes)) for minutes in (20, 10, 0)]
    url_map = {
        (dt, band): hsd.band_urls(dt, band, segments, args.cache)
        for minutes, dt in slots
        for band in ((13, signal_band) if minutes else (signal_band,))
    }
    urls = list(dict.fromkeys(url for group in url_map.values() for url in group))
    paths = dict(zip(urls, hsd.fetch_many(urls, args.cache, max_workers=4), strict=True))

    def read_band(dt, band):
        out = np.full(coords[0].shape, np.nan)
        for url in url_map[(dt, band)]:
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
            panel.update(origin=args.center, step_km=VIS_STEP,
                         field=(signal if day else signal-ir).astype("float32"))
        if day:
            angle = solar_zenith(dt.isoformat(), *args.center)
            signal = signal / max(np.cos(np.radians(angle)), .15)
        images.append(low_cloud(signal, ir, day))
        if minutes == 10 and panel is not None and not day:
            panel["mask"] = ~np.isfinite(images[-1])
    return images


def wind_search(args):
    return max(75., args.search*hsd.NMI_KM)


def fix_history(args):
    path = getattr(args, "history_file", None)
    if args.storm or path:
        return rules.load_history(args.storm or "single", path)[1]
    return []


ASCAT_MAX_FT = 3.5


def prior_ft(args, now, rows):
    recent = max((r for r in rows if now-24*rules.HOUR <= rules.instant(r["utc"]) < now),
                 key=lambda r: rules.instant(r["utc"]), default=None)
    if recent:
        return float(recent["FT"])
    if getattr(args, "seed", None):
        return rules.expand_seed(args.seed)[-1]
    return None


def ascat_guard(args, now, rows=None):
    if rows is None:
        rows = fix_history(args)
    ft = prior_ft(args, now, rows)
    rejection = dict(used=False, reason="storm_too_strong") if ft is not None and ft > ASCAT_MAX_FT else None
    return rows, ft, rejection


def ascat_fix(args, utc, rows=None, panel=None, *, checked=False):
    now = rules.instant(utc)
    if rows is None or not checked:
        rows, _, rejection = ascat_guard(args, now, rows)
        if rejection:
            return rejection
    motion = estimate_motion(rows, now, args.center)
    scene, reason = None, "insufficient_coverage"
    for ref, center, half in search_windows(now, args.center, motion, args.ascat_hours):
        if scene and abs(ref-now)-half*rules.HOUR > abs(when-now):
            break
        center_at = partial(pass_center, center, motion) if motion is not None else None
        candidate, error = ascat_nrt.retrieve(ref, center, half, wind_search(args),
                                               guard=True, center_at=center_at)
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
    target = hsd.xy_to_latlon(*fit.center, *args.center)
    if panel:
        x, y = vectors[:2]
        keep = np.hypot(x-fit.center[0], y-fit.center[1]) < 200
        panel["vectors"] = tuple(v[keep] for v in vectors[:4])
    return dict(used=True, mode="day_b04" if day else "night_b07_b13",
                solar_zenith_deg=zenith, raw_center=list(map(float, target)),
                confidence=fit.confidence, score=fit.score, shift_km=fit.shift_km,
                n_vectors=fit.n_vectors, quadrants=fit.quadrants)
