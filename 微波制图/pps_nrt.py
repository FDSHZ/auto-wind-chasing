"""NASA PPS 1C near-real-time swath search and measured coverage checks."""
import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.client import HTTPException, IncompleteRead
import netrc
import os
from pathlib import Path
import re
import shlex
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from microwave_inputs import (LOW_BANDS, NO_SSMIS_10, SEGMENTED, SSMIS_KEYS, Scene,
                              concat_scenes, needed_channels, read_scene, sensor_key)

UTC = timezone.utc
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "缓存"
HOST = "jsimpsonhttps.pps.eosdis.nasa.gov"
BASE = f"https://{HOST}"
RESEARCH_HOST = "arthurhouhttps.pps.eosdis.nasa.gov"
RESEARCH_BASE = f"https://{RESEARCH_HOST}"


def pps_email():
    value = os.environ.get("PPS_EMAIL", "").strip()
    env = ROOT.parent / ".env"
    if not value and env.is_file():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"^\s*(?:export\s+)?PPS_EMAIL\s*=(.*)$", line)
            if match:
                value = " ".join(shlex.split(match[1], comments=True)).strip()
                break
    if not value:
        try:
            hosts = netrc.netrc().hosts
            for host in (HOST, RESEARCH_HOST):
                if host in hosts and hosts[host][0].strip():
                    value = hosts[host][0].strip()
                    break
        except (OSError, netrc.NetrcParseError):
            pass
    if not re.fullmatch(r"[^\s@:]+@[^\s@:]+", value):
        raise ValueError("请在仓库根目录 .env 中配置 PPS_EMAIL，填写已注册 NASA PPS 的邮箱。")
    return value.lower()


CHUNK_SIZE = 256 * 1024
MAX_DOWNLOAD_ATTEMPTS = 5
_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


def pps_open(path, *, research=False, start=0):
    email = pps_email()
    token = base64.b64encode(f"{email}:{email}".encode()).decode("ascii")
    request = Request((RESEARCH_BASE if research else BASE) + path)
    request.add_unredirected_header("Authorization", "Basic " + token)
    if start > 0:
        request.add_header("Range", f"bytes={start}-")
    return urlopen(request, timeout=60)


def listing(path):
    try:
        with pps_open("/text/1C/" + path) as response:
            return response.read().decode("utf-8").splitlines()
    except HTTPError as error:
        if error.code == 404:
            return []
        raise


SATELLITES = {"gmi": 39574, "amsr2": 38337, "f16": 28054, "f17": 29522, "f18": 35951,
              "amsr3": 64694, "mwi": 59481}
TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP={}&FORMAT=TLE"
HALF_WIDTH = {"GMI": 693, "AMSR2": 975, "SSMIS": 1104, "AMSR3": 975, "WSFM": 1000}


def sensor_folder(platform):
    if platform.startswith("f"):
        return "SSMIS"
    return "WSFM" if platform == "mwi" else platform.upper()


@dataclass(frozen=True)
class Granule:
    name: str
    platform: str
    start: datetime
    end: datetime
    orbit: str

    @property
    def folder(self):
        return sensor_folder(self.platform)


@dataclass
class Overpass:
    scene: Scene
    paths: list[Path]
    overpass_utc: str
    distance_km: float
    source: str = "PPS NRT"


def parse_granule(name):
    match = re.search(r"(\d{8})-S(\d{6})-E(\d{6})(?:\.(\d+)\.)?", name)
    if not match or not re.fullmatch(
            r"1C(?:-R)?\.[\w.-]+\.(?:RT-NC|NC4?|RT-H5|H(?:DF)?5)(?:\.gz)?", name, re.I):
        return None
    platform = re.search(r"\b(?:(?:DMSP-?F?|F)(1[678])|AMSR[23]|GMI|MWI|WSFM1?)\b", name.upper())
    if not platform:
        return None
    try:
        start, end = [datetime.strptime(match[1] + stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
                      for stamp in (match[2], match[3])]
    except ValueError:
        return None
    if end < start:
        end += timedelta(days=1)
    key = "f" + platform[1] if platform[1] else sensor_key(platform[0])
    return Granule(name, key, start, end, match[4] or "")


def time_window(utc, hours):
    latest = utc == "latest"
    if hours is None:
        hours = 12 if latest else 3
    if not np.isfinite(hours) or hours <= 0:
        raise ValueError("--lookback-hours 必须为正数。")
    ref = datetime.now(UTC) if latest else datetime.fromisoformat(utc)
    ref = ref.replace(tzinfo=ref.tzinfo or UTC).astimezone(UTC)
    span = timedelta(hours=hours)
    return ref, ref - span, ref if latest else ref + span


def find_granules(sensor, lower, upper, *, band=89):
    folders = list(HALF_WIDTH) if sensor == "auto" else [sensor_folder(sensor)]
    files = {}
    for folder in folders:
        if band == 10 and folder == "SSMIS":
            continue
        for line in listing(folder + "/"):
            name = line.strip().rstrip("/").split("/")[-1]
            item = parse_granule(name)
            if item and item.folder == folder and sensor in ("auto", folder.lower(), item.platform):
                if item.start <= upper and item.end >= lower:
                    files[name] = item
    return sorted(files.values(), key=lambda f: f.start)


@dataclass(frozen=True)
class Orbit:
    epoch: datetime
    inclination: float
    node: float
    eccentricity: float
    perigee: float
    anomaly: float
    motion: float


def parse_tles(body):
    result = {}
    lines = body.splitlines()
    for a, b in zip(lines, lines[1:]):
        if not a.startswith("1 ") or not b.startswith("2 ") or a[2:7] != b[2:7]:
            continue
        try:
            year = int(a[18:20])
            epoch = datetime(2000 + year if year < 57 else 1900 + year, 1, 1, tzinfo=UTC)
            epoch += timedelta(days=float(a[20:32]) - 1)
            inc, node, ecc, arg, anomaly, revs = map(float, (
                b[8:16], b[17:25], "0." + b[26:33], b[34:42], b[43:51], b[52:63]))
            if 0 < revs < 20 and 0 <= ecc < 1 and np.isfinite([inc, node, arg, anomaly]).all():
                result[int(a[2:7])] = Orbit(epoch, np.radians(inc), np.radians(node), ecc,
                                            np.radians(arg), np.radians(anomaly), revs*2*np.pi/86400)
        except (ValueError, OverflowError):
            continue
    return result


def load_tles(cache):
    path = cache / "tle_cache.txt"
    previous = {}
    try:
        previous = parse_tles(path.read_text(encoding="utf-8"))
        if previous and datetime.now(UTC).timestamp() - path.stat().st_mtime < 86400:
            return previous
    except (OSError, UnicodeError):
        pass
    # GPM and GOSAT-GW are in resource, DMSP and WSF-M1 in weather.
    bodies = []
    for group in ("resource", "weather"):
        try:
            with urlopen(TLE_URL.format(group), timeout=25) as response:
                body = response.read().decode("ascii")
            if parse_tles(body).keys() & set(SATELLITES.values()):
                bodies.append(body)
        except (OSError, HTTPException, UnicodeError):
            continue
    combined = "\n".join(bodies)
    if len(bodies) == 2:
        try:
            path.write_text(combined, encoding="ascii")
        except OSError:
            pass
    previous.update(parse_tles(combined))
    return previous


def distance(lat, lon, center):
    """Great-circle km for degree inputs, including antimeridian crossings."""
    a = (np.sin(np.radians(lat-center[0])/2)**2 + np.cos(np.radians(lat))
         * np.cos(np.radians(center[0])) * np.sin(np.radians(lon-center[1])/2)**2)
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def closest(orbit, start, end, center):
    seconds = (end-start).total_seconds()
    offsets = np.arange(0, seconds, 25.0)
    offsets = np.append(offsets, seconds)
    dt = (start-orbit.epoch).total_seconds() + offsets
    n, e = orbit.motion, orbit.eccentricity
    a = (398600.4418/n**2)**(1/3)
    c = np.cos(orbit.inclination)
    # Secular J2 rates in rad/s for mean elements (km, seconds).
    rate = 1.5 * 1.08262668e-3 * n * (6378.137/(a*(1-e*e)))**2
    node = orbit.node - rate*c*dt
    arg = orbit.perigee + rate*(5*c*c-1)*dt/2
    # TLE mean motion already includes the first-order mean-anomaly drift.
    mean = orbit.anomaly + n*dt
    eccentric = mean
    for _ in range(5):
        eccentric = mean + e*np.sin(eccentric)
    u = arg + np.arctan2(np.sqrt(1-e*e)*np.sin(eccentric), np.cos(eccentric)-e)
    days = (start.timestamp()+offsets)/86400 - 10957.5
    gmst = np.radians((280.46061837 + 360.98564736629*days) % 360)
    lon = node + np.arctan2(c*np.sin(u), np.cos(u)) - gmst
    lat = np.arcsin(np.sin(orbit.inclination)*np.sin(u))
    km = distance(np.degrees(lat), np.degrees(lon), center)
    i = np.argmin(km)
    return float(km[i]), start + timedelta(seconds=float(offsets[i]))


def short_segment(item):
    return timedelta(0) < item.end-item.start <= timedelta(minutes=10)


def adjacent(left, right):
    return (left.platform == right.platform in SEGMENTED
            and short_segment(left) and short_segment(right)
            and 0 <= (right.start-left.end).total_seconds() <= 30)


def candidates(files, orbits, center, ref, lower, upper):
    groups = []
    segments = sorted((f for f in files if f.platform in SEGMENTED and short_segment(f)),
                      key=lambda f: (f.platform, f.start))
    fallback = []
    selected = {}
    for item in files:
        start, end = max(item.start, lower), min(item.end, upper)
        orbit = orbits.get(SATELLITES.get(item.platform))
        if orbit is None or abs(ref-orbit.epoch) > timedelta(days=7):
            # Check the full duration, even if the query clips an orbit to minutes.
            if short_segment(item):
                fallback.append(([item], min(max(ref, start), end)))
            continue
        km, when = closest(orbit, start, end, center)
        if km <= HALF_WIDTH[item.folder] + 250:
            if item.platform in SEGMENTED and short_segment(item):
                selected[item] = (km, when)
            else:
                groups.append(([item], when))

    # Extend only from actual hits, so a boundary cannot pull in a whole orbit.
    expanded = set(selected)
    for left, right in zip(segments, segments[1:]):
        if adjacent(left, right):
            if left in selected and (left.end-selected[left][1]).total_seconds() <= 120:
                expanded.add(right)
            if right in selected and (selected[right][1]-right.start).total_seconds() <= 120:
                expanded.add(left)
    chunks = []
    for item in segments:
        if item in expanded:
            if not chunks or not adjacent(chunks[-1][-1], item):
                chunks.append([])
            chunks[-1].append(item)
    for chunk in chunks:
        _, when = min(selected[f] for f in chunk if f in selected)
        groups.append((chunk, when))

    def priority(pair):
        group, when = pair
        delta = abs((when-ref).total_seconds())
        return round(delta/60), group[0].folder == "SSMIS", delta

    groups.extend(sorted(fallback, key=lambda pair: abs(pair[1]-ref))[:3])
    return [group for group, _ in sorted(groups, key=priority)]


def download(item, cache, *, validate=None):
    path = cache / item.name
    if path.is_file() and path.stat().st_size and (not validate or validate(path)):
        return path
    resource = f"/1C/{item.folder}/{item.name}"
    if item.name.upper().startswith("1C-R."):
        resource = f"/1CR/{item.name}"
    target = {"prefix": "/text"}

    def open_file(start=0):
        kwargs = {"start": start} if start > 0 else {}
        if target["prefix"]:
            try:
                return pps_open(target["prefix"] + resource, **kwargs)
            except HTTPError as error:
                if error.code != 404:
                    raise
                target["prefix"] = ""
        return pps_open(resource, **kwargs)

    return save_download(None, path, validate=validate, opener=open_file)


def _download_progress(name, done, total, session_start, started, last_print, *, force=False, end=False):
    if not sys.stderr.isatty():
        return last_print
    now = time.monotonic()
    if not force and not end and now - last_print < 0.25:
        return last_print
    elapsed = max(now - started, 1e-6)
    speed_kb = (done - session_start) / 1024 / elapsed
    if total:
        pct = min(100.0, 100.0 * done / total)
        line = f"\r  正在下载 {name}: {done/1048576:.1f} / {total/1048576:.1f} MB ({pct:.0f}%, {speed_kb:.0f} KB/s)"
    else:
        line = f"\r  正在下载 {name}: {done/1048576:.1f} MB ({speed_kb:.0f} KB/s)"
    sys.stderr.write(line + ("\n" if end else ""))
    sys.stderr.flush()
    return now


def _stream_into_part(current, part, start, *, validate, opener, reset_416, session_start, started,
                      progress, progress_cb=None):
    headers = getattr(current, "headers", None) or {}
    status = getattr(current, "status", None)
    if status is None:
        status = getattr(current, "code", None)
    total = None
    mode = "wb"
    if start > 0:
        if status == 416:
            return "reset_416", start, total, OSError("服务器拒绝 Range 续传（416）。"), False
        if status == 206:
            match = _RANGE_RE.match(str(headers.get("Content-Range", "")).strip())
            if not match or int(match[1]) != start:
                return "reset_416", start, total, OSError("服务器返回的 Content-Range 与续传偏移不符。"), False
            mode = "ab"
            total = None if match[3] == "*" else int(match[3])
        elif status == 200:
            start = 0
            session_start = 0
            mode = "wb"
            size = headers.get("Content-Length")
            total = int(size) if size else None
        elif opener is not None:
            return "retry", start, total, OSError("服务器未返回有效的 206 续传响应。"), False
        else:
            mode = "wb"
            start = 0
    else:
        size = headers.get("Content-Length")
        total = int(size) if size else None

    done = start
    interrupted = False
    last_error = None
    with open(part, mode) as output:
        while True:
            try:
                chunk = current.read(CHUNK_SIZE)
            except (IncompleteRead, OSError, HTTPException) as error:
                if isinstance(error, IncompleteRead) and error.partial:
                    output.write(error.partial)
                    done += len(error.partial)
                    if progress_cb is not None:
                        progress_cb(len(error.partial))
                output.flush()
                last_error = error
                interrupted = True
                break
            if not chunk:
                break
            output.write(chunk)
            done += len(chunk)
            if progress_cb is not None:
                progress_cb(len(chunk))
            else:
                progress["last"] = _download_progress(
                    part.name[:-5], done, total, session_start, started, progress["last"])
                progress["shown"] = progress["shown"] or sys.stderr.isatty()
        output.flush()

    if not interrupted and (total is None or done == total) and done > 0:
        if progress_cb is None and (progress["shown"] or sys.stderr.isatty()):
            progress["last"] = _download_progress(
                part.name[:-5], done, total, session_start, started, progress["last"], force=True, end=True)
            progress["shown"] = False
        return "done", done, total, None, False
    if not interrupted and done == 0:
        part.unlink(missing_ok=True)
        return "empty", 0, total, OSError("微波文件下载不完整。"), False
    if not interrupted and total is not None and done < total:
        last_error = OSError("连接提前断开。")
    if done == 0:
        part.unlink(missing_ok=True)
    return "retry", done, total, last_error, mode == "wb"


def save_download(response, path, *, validate=None, opener=None, max_attempts=MAX_DOWNLOAD_ATTEMPTS,
                  progress_cb=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    start = part.stat().st_size if opener is not None and part.is_file() else 0
    session_start = start
    started = time.monotonic()
    progress = {"last": started, "shown": False}
    reset_416 = False
    attempts = 0
    limit = max(1, max_attempts) if opener is not None else 1
    last_error = None
    last_total = None

    while attempts < limit:
        current = response
        if opener is not None:
            try:
                current = opener(start)
            except HTTPError as error:
                if start > 0 and error.code == 416 and not reset_416:
                    reset_416 = True
                    part.unlink(missing_ok=True)
                    start = session_start = 0
                    continue
                if start == 0 and attempts == 0:
                    raise
                if error.code in (401, 403, 404):
                    if progress["shown"]:
                        sys.stderr.write("\n")
                        sys.stderr.flush()
                    raise
                last_error = error
                attempts += 1
                continue
            except (OSError, HTTPException) as error:
                if start == 0 and attempts == 0:
                    raise
                last_error = error
                attempts += 1
                continue

        with current:
            outcome, done, last_total, error, reset_session = _stream_into_part(
                current, part, start, validate=validate, opener=opener,
                reset_416=reset_416, session_start=session_start, started=started, progress=progress,
                progress_cb=progress_cb)
        if reset_session:
            session_start = 0
        if outcome == "done":
            if validate and not validate(part):
                part.unlink(missing_ok=True)
                raise OSError("下载内容不是有效的 HDF5 / NetCDF4 文件，请检查数据源和账号权限。")
            part.replace(path)
            return path
        if outcome == "reset_416" and opener is not None and not reset_416:
            reset_416 = True
            part.unlink(missing_ok=True)
            start = session_start = 0
            continue
        start = done
        last_error = error
        attempts += 1
        if outcome == "empty" and opener is None:
            break

    if progress["shown"]:
        sys.stderr.write("\n")
        sys.stderr.flush()
    if part.is_file() and part.stat().st_size:
        cached_mb = part.stat().st_size / 1048576
        raise OSError(
            f"微波文件下载不完整（已缓存 {cached_mb:.1f} MB 到 {part.name}，可重跑续传）：{last_error}"
        ) from last_error
    part.unlink(missing_ok=True)
    raise OSError(f"微波文件下载不完整：{last_error}") from last_error


def scan_stamp(when):
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def measured(scene, center, channel, lower, upper, *, overpass_time=None, center_at=None):
    bounds = [np.datetime64(t.replace(tzinfo=None), "ms") for t in (lower, upper)]
    cache = {}

    def target_for(stamp):
        minute = np.datetime64(stamp, "m")
        key = str(minute)
        if key not in cache:
            cache[key] = center_at(minute.astype(datetime).replace(tzinfo=UTC))
        return cache[key]

    best = None
    for fields in scene.horns.values():
        times = fields.get("scan_utc")
        if times is None and overpass_time is not None:
            # TC PRIMED supplies a single UTC for the crop, not per-row times.
            times = np.full(len(fields["lat"]), np.datetime64(overpass_time.replace(tzinfo=None), "ms"))
        if times is None:
            continue
        lat, lon = fields["lat"], fields["lon"]
        valid = (abs(lat) <= 90) & (lon >= -180) & (lon <= 360)
        valid &= fields.get("valid", True)
        valid &= ((times >= bounds[0]) & (times <= bounds[1]))[:, None]
        for pol in needed_channels(channel):
            valid &= np.isfinite(fields[pol])
        rows, cols = np.nonzero(valid)
        if not rows.size:
            continue
        if center_at is None:
            km = distance(lat[rows, cols], lon[rows, cols], center)
            i = np.argmin(km)
            if best is None or km[i] < best[0]:
                best = float(km[i]), times[rows[i]].astype(datetime).replace(tzinfo=UTC)
        else:
            # np.nonzero returns row-major indices. Slice each run once instead
            # of scanning the entire orbit's index array for every scan line.
            starts = np.flatnonzero(np.diff(rows)) + 1
            for begin, end in zip(np.r_[0, starts], np.r_[starts, len(rows)]):
                row = rows[begin]
                sel = cols[begin:end]
                stamp = times[row]
                km = distance(lat[row, sel], lon[row, sel], target_for(stamp))
                i = np.argmin(km)
                if best is None or km[i] < best[0]:
                    best = float(km[i]), stamp.astype(datetime).replace(tzinfo=UTC)
    return best


def search_settings(center, sensor, band, channel, width_km):
    sensor = sensor_key(sensor)
    if band == 10 and sensor in SSMIS_KEYS:
        raise ValueError(NO_SSMIS_10)
    radius = max(75.0, width_km * 0.45)
    if band in LOW_BANDS:
        if band != 37 or channel != "COLOR":
            channel = "H"
        radius = min(100.0, radius)
    else:
        radius = min(150.0, radius)
    if sensor not in ("auto", "ssmis", *SATELLITES):
        raise ValueError("仅支持 GMI、AMSR2、AMSR3、MWI、SSMIS 或 F16/F17/F18。")
    if not (-90 <= center[0] <= 90 and -180 <= center[1] <= 180):
        raise ValueError("请检查中心经纬度。")
    return sensor, channel, radius


def fetch_overpass(center, *, utc="latest", sensor="auto", window_hours=None,
                   width_km=160.0, channel="PCT", cache=CACHE, band=89, budget=None, center_at=None):
    """Use 12 hours back for latest, or ±3 hours around an ISO UTC unless overridden."""
    sensor, channel, radius = search_settings(center, sensor, band, channel, width_km)
    ref, lower, upper = time_window(utc, window_hours)
    files = find_granules(sensor, lower, upper, band=band)
    if not files:
        raise ValueError("所选时段没有 PPS 1C 文件。")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    orbits = load_tles(cache)
    attempts = candidates(files, orbits, center, ref, lower, upper)
    return try_groups(attempts, files, cache, center, channel, band, lower, upper, radius, budget,
                      center_at=center_at)


def try_groups(attempts, files, cache, center, channel, band, lower, upper, radius, budget=None,
               *, cached=False, center_at=None):
    def paths_for(group):
        return [cache / f.name if cached else download(f, cache) for f in group]

    last_error = None
    for group in attempts:
        try:
            if budget is not None and not short_segment(group[0]):
                path = cache / group[0].name
                if not (path.is_file() and path.stat().st_size) and not budget.allow():
                    break
            paths = paths_for(group)
            scene = concat_scenes([read_scene(path, channel, group[0].platform, band=band) for path in paths])
            hit = measured(scene, center, channel, lower, upper, center_at=center_at)
            if not hit or hit[0] > radius:
                del scene
                continue
            if group[0].platform in SEGMENTED and len(group) == 1:
                item = group[0]
                extra = [f for f in files if
                         (adjacent(f, item) and (hit[1]-item.start).total_seconds() <= 120)
                         or (adjacent(item, f) and (item.end-hit[1]).total_seconds() <= 120)]
                if extra:
                    ordered = sorted([item, *extra], key=lambda f: f.start)
                    paths = paths_for(ordered)
                    scene = concat_scenes([read_scene(path, channel, item.platform, band=band) for path in paths])
                    hit = measured(scene, center, channel, lower, upper, center_at=center_at)
                    if not hit or hit[0] > radius:
                        continue
            km, when = hit
            return Overpass(scene, paths, scan_stamp(when), km)
        except HTTPError as error:
            if error.code != 404:
                raise
            last_error = str(error)
        except (OSError, HTTPException, ValueError, KeyError) as error:
            last_error = str(error)
    detail = f" 最后一次读取失败：{last_error}" if last_error else ""
    raise ValueError("时段内未找到有效亮温和扫描时间覆盖中心的过境，请扩大时间窗。" + detail)

