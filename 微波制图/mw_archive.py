"""Historical storm tracks, NOAA TC PRIMED crops and NASA PPS Research orbits."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import h5py
import numpy as np

from microwave_inputs import LOW_BANDS, SEGMENTED, SSMIS_KEYS, concat_scenes, hdf_array, read_scene, sensor_key
import pps_nrt as pps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from zhuifeng_common import DownloadProgress
finally:
    sys.path.pop(0)

UTC = timezone.utc
S3 = "https://noaa-nesdis-tcprimed-pds.s3.amazonaws.com/"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
PRODUCTS = dict(amsr2="GCOMW1AMSR2", amsr3="GOSATGWAMSR3", gmi="GPMGMI",
                f16="F16SSMIS", f17="F17SSMIS", f18="F18SSMIS", mwi="WSFM1MWI")
READ_ERRORS = (OSError, HTTPException, ValueError, KeyError, RuntimeError, ElementTree.ParseError)
GRACE = timedelta(hours=12)
NEAR_CACHE = timedelta(minutes=30)
CMR_PLATFORMS = {"amsr2", "gmi", "f16", "f17", "f18"}


def iso(when):
    return when.isoformat().replace("+00:00", "Z")


def load_track(value, *, track=None):
    directory = str(Path(__file__).resolve().parents[1] / "自动德法")
    sys.path.insert(0, directory)
    try:
        from hsd_inputs import replay_track, normalize_storm_number
    finally:
        sys.path.pop(0)
    # A file can have an ATCF-looking name or contain a b-deck. Neither is an online ID.
    number = None if Path(value).expanduser().is_file() else normalize_storm_number(value)
    return (track if track is not None else replay_track(value)), number


def bounds(track):
    points = track["points"]
    return tuple(datetime.fromisoformat(p["utc"]) for p in (points[0], points[-1]))


def track_center(track, when):
    """Slerp along the shorter great-circle arc. Clamp only within 12 h of the ends."""
    first, last = bounds(track)
    if not first - GRACE <= when <= last + GRACE:
        raise ValueError(f"目标时刻超出路径首尾 12 小时。路径有效 UTC 为 {iso(first)} 至 {iso(last)}。")
    points = track["points"]
    if when <= first or when >= last:
        point = points[0] if when <= first else points[-1]
        return point["lat"], point["lon"]

    def vector(p):
        lat, lon = np.radians([p["lat"], p["lon"]])
        return np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])

    start = first
    for left, right in zip(points, points[1:]):
        end = datetime.fromisoformat(right["utc"])
        if when <= end:
            f = (when-start) / (end-start)
            a, b = vector(left), vector(right)
            angle = np.arccos(np.clip(a @ b, -1, 1))
            if np.pi - angle < 1e-9:
                raise ValueError("相邻路径点互为对跖点，无法确定球面插值方向。")
            x, y, z = a if angle < 1e-9 else np.sin((1-f)*angle)*a + np.sin(f*angle)*b
            return float(np.degrees(np.arctan2(z, np.hypot(x, y)))), float(np.degrees(np.arctan2(y, x)))
        start = end


def accepts(platform, sensor, band):
    if platform not in PRODUCTS or (band == 10 and platform in SSMIS_KEYS):
        return False
    return sensor in ("auto", platform) or (sensor == "ssmis" and platform in SSMIS_KEYS)


@dataclass(frozen=True)
class Crop:
    name: str
    stage: str
    storm: str
    platform: str
    when: datetime

    @property
    def key(self):
        return f"v01r01/{self.stage}/{self.storm[4:]}/{self.storm[:2]}/{self.storm[2:4]}/{self.name}"


def parse_crop(name):
    match = re.fullmatch(
        r"TCPRIMED_v01r01-(final|preliminary)_((?:WP|SH|IO|AL|EP|CP)\d{6})_"
        r"(AMSR2|AMSR3|SSMIS|GMI|MWI)_([A-Z0-9-]+)_\d+_(\d{14})\.nc", name)
    if not match:
        return None
    stage, storm, instrument, satellite, stamp = match.groups()
    platform = sensor_key(satellite if instrument == "SSMIS" else instrument)
    if instrument == "SSMIS" and platform not in ("f16", "f17", "f18"):
        return None
    try:
        when = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return None
    return Crop(name, stage, storm, platform, when)


def list_keys(prefix):
    params = {"list-type": 2, "prefix": prefix}
    while True:
        with urlopen(S3 + "?" + urlencode(params), timeout=30) as response:
            root = ElementTree.fromstring(response.read())
        for node in root.findall("{*}Contents/{*}Key"):
            if node.text and node.text.startswith(prefix):
                yield node.text
        token = root.findtext("{*}NextContinuationToken")
        if not token or token == params.get("continuation-token"):
            break
        params["continuation-token"] = token


def storm_id(number):
    if number and number.basin:
        return number.basin.upper() + number.number + number.year


def prefixes(track, number, stage):
    base = f"v01r01/{stage}/"
    if storm_id(number):
        yield f"{base}{number.year}/{number.basin.upper()}/{number.number}/"
        return
    # JMA has its own numbering. Local tracks may cross basin or season boundaries.
    regions = set()
    for point in track["points"]:
        year = datetime.fromisoformat(point["utc"]).year
        lat, lon = point["lat"], point["lon"]
        if number:
            regions.add((year, "WP"))
            regions.add((int(number.year), "WP"))
        else:
            if lat >= -3:
                for basin, west, east in (("IO", 0, 105), ("WP", 95, 185), ("CP", 175, 225),
                                          ("EP", 215, 285), ("AL", 255, 365)):
                    if west <= lon % 360 <= east or west <= lon % 360 + 360 <= east:
                        regions.add((year, basin))
            if lat <= 3:
                regions.update(((year, "SH"), (year+1, "SH")))
    for year, basin in sorted(regions):
        yield f"{base}{year}/{basin}/"


def crops(track, number, sensor, band, lower, upper, *, cache=None):
    ident = storm_id(number)
    first, last = bounds(track)
    lower, upper = max(lower, first-GRACE), min(upper, last+GRACE)

    def eligible(item):
        return (item and lower <= item.when <= upper and accepts(item.platform, sensor, band)
                and (not ident or item.storm == ident)
                and (not number or ident or item.storm.startswith("WP")))

    if cache is not None:
        for path in cache.glob("TCPRIMED_*.nc"):
            item = parse_crop(path.name)
            if eligible(item) and path.is_file() and h5py.is_hdf5(path):
                yield item
        return
    for stage in ("final", "preliminary"):
        for prefix in prefixes(track, number, stage):
            try:
                for key in list_keys(prefix):
                    item = parse_crop(key.rsplit("/", 1)[-1])
                    if eligible(item) and key.startswith(prefix) and key == item.key:
                        yield item
            except READ_ERRORS as error:
                print(f"TC PRIMED 目录 {prefix} 查询失败：{error}", file=sys.stderr)


def crop_path(item, cache, *, progress_cb=None):
    path = cache / item.name
    if not path.is_file() or not h5py.is_hdf5(path):
        cache.mkdir(parents=True, exist_ok=True)

        def open_crop(start=0):
            if start > 0:
                request = Request(S3 + item.key, headers={"Range": f"bytes={start}-"})
                return urlopen(request, timeout=60)
            return urlopen(S3 + item.key, timeout=60)

        kwargs = {} if progress_cb is None else {"progress_cb": progress_cb}
        pps.save_download(None, path, validate=h5py.is_hdf5, opener=open_crop, **kwargs)
    return path


def prefetch_crops(names, cache=pps.CACHE, max_workers=4):
    """仅预取公开裁剪文件，按首次出现顺序返回就绪路径（含有效缓存）。"""
    cache = Path(cache)
    names = dict.fromkeys(names)
    ready = {}
    pending = []
    for name in names:
        item = parse_crop(name)
        if item is None:
            continue
        path = cache / name
        if path.is_file() and h5py.is_hdf5(path):
            ready[name] = path
        else:
            pending.append(item)

    progress = DownloadProgress(len(pending))

    def fetch(item):
        try:
            if len(pending) <= 1:
                return crop_path(item, cache)
            path = crop_path(item, cache, progress_cb=progress.update)
            progress.update(completed=True)
            return path
        except READ_ERRORS as error:
            message = f"预拉取跳过 {item.name}：{error}"
            try:
                (cache / f"{item.name}.part").unlink(missing_ok=True)
            except OSError as cleanup:
                message += f"（清理失败：{cleanup}）"
            progress.message(message)
            return None

    if len(pending) <= 1:
        for item in pending:
            ready[item.name] = fetch(item)
    else:
        try:
            with ThreadPoolExecutor(max_workers=min(4, max_workers, len(pending))) as pool:
                for item, path in zip(pending, pool.map(fetch, pending)):
                    ready[item.name] = path
        finally:
            progress.update(final=True)
    return [ready[name] for name in names if ready.get(name) is not None]


def matches_storm(path, center):
    with h5py.File(path, "r") as file:
        group = file.get("overpass_storm_metadata")
        if group is None or not {"storm_latitude", "storm_longitude"}.issubset(group):
            return False
        lat, lon = (hdf_array(group[k]).item() for k in ("storm_latitude", "storm_longitude"))
    return -90 <= lat <= 90 and -180 <= lon <= 360 and pps.distance(lat, lon, center) <= 300


def match_atcf_track(storm, track):
    """Verify a candidate ATCF storm against track via a ~5 KB UCAR b-deck before downloading crops."""
    basin, num, year = storm[:2].lower(), storm[2:4], storm[4:]
    url = f"https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/{year}/b{basin}{num}{year}.dat"
    try:
        with urlopen(url, timeout=15) as response:
            text = response.read().decode("utf-8", errors="replace")
    except READ_ERRORS:
        return None
    directory = str(Path(__file__).resolve().parents[1] / "自动德法")
    sys.path.insert(0, directory)
    try:
        from hsd_inputs import parse_bdeck
    finally:
        sys.path.pop(0)
    try:
        candidate = parse_bdeck(text, storm)
    except ValueError:
        return None
    first, last = bounds(track)
    overlaps = [pps.distance(p["lat"], p["lon"], track_center(track, t)) <= 300
                for p in candidate["points"]
                if first <= (t := datetime.fromisoformat(p["utc"])) <= last]
    return bool(overlaps and int(sum(overlaps)) * 2 >= len(overlaps))


def list_overpasses(track, number, sensor="auto", band=89, cache=pps.CACHE):
    cache = Path(cache)
    sensor = sensor_key(sensor)
    first, last = bounds(track)
    groups = defaultdict(dict)
    for local in (cache, None):
        for item in crops(track, number, sensor, band, first-GRACE, last+GRACE, cache=local):
            group = groups[item.storm]
            key = (item.when, item.platform)
            if key not in group or item.stage == "final":
                group[key] = item
    rows = []
    for storm, group in groups.items():
        if not storm_id(number):
            # Prefer an already-cached crop or lightweight b-deck check before downloading a full crop.
            middle = first + (last-first)/2
            sample = min(group.values(), key=lambda c: (not (cache / c.name).is_file(),
                                                        c.platform not in (*SSMIS_KEYS, "gmi"),
                                                        abs(c.when-middle)))
            cached_sample = cache / sample.name
            matched = None if cached_sample.is_file() else match_atcf_track(storm, track)
            if matched is False:
                continue
            if matched is None:
                try:
                    if not matches_storm(crop_path(sample, cache), track_center(track, sample.when)):
                        continue
                except READ_ERRORS as error:
                    print(f"无法核验 {sample.name}：{error}", file=sys.stderr)
                    continue
        rows.extend(group.values())
    if rows:
        return [dict(utc=iso(c.when), sensor=c.platform, name=c.name, source="NOAA TC PRIMED")
                for c in sorted(rows, key=lambda c: (c.when, c.platform, c.name))]
    return list_pps(track, sensor, band, cache)


def locked_channel(path, platform, center, lower, upper, choices, **timing):
    """Try other requested channels on this file only. Never change orbit or relax distance limits."""
    for band, channel, radius in choices:
        try:
            scene = read_scene(path, channel, platform, band=band)
        except (KeyError, ValueError):
            if (band, channel, radius) == choices[-1]:
                raise
            continue
        hit = pps.measured(scene, center, channel, lower, upper, **timing)
        if hit is not None:
            return scene, hit, band, channel, radius
        del scene
    raise ValueError("所选过境在目标时段内无有效亮温像元或扫描时间，请改选相邻过境。")


def try_crops(items, track, number, cache, ref, lower, upper, channel, band, radius, *, choices=None):
    verdict = {}
    for item in sorted(items, key=lambda c: (abs(c.when-ref), c.stage, c.name)):
        try:
            center = track_center(track, item.when)
            if not storm_id(number) and not (cache / item.name).is_file():
                if item.storm not in verdict:
                    verdict[item.storm] = match_atcf_track(item.storm, track)
                if verdict[item.storm] is False:
                    continue
            path = crop_path(item, cache)
            if not storm_id(number) and not matches_storm(path, center):
                continue
            if choices:
                scene, hit, _, _, radius = locked_channel(path, item.platform, center, lower, upper,
                                                          choices, overpass_time=item.when)
            else:
                scene = read_scene(path, channel, item.platform, band=band)
                hit = pps.measured(scene, center, channel, lower, upper, overpass_time=item.when)
            if hit and hit[0] <= radius:
                return pps.Overpass(scene, [path], iso(item.when), hit[0], "NOAA TC PRIMED")
        except READ_ERRORS as error:
            print(f"跳过 {item.name}：{error}", file=sys.stderr)


def research_day(day):
    directory = f"/gpmdata/{day:%Y/%m/%d}/1C/"
    try:
        with pps.pps_open("/text" + directory, research=True) as response:
            lines = response.read().decode("utf-8").splitlines()
    except HTTPError as error:
        if error.code == 404:
            return
        if error.code in (401, 403):
            raise ValueError("PPS Research 拒绝访问，请核对 PPS_EMAIL 和账号权限。") from error
        raise
    for line in lines:
        path = line.strip()
        if not path.startswith(directory):
            continue
        item = pps.parse_granule(path[len(directory):])
        if item and is_research(item):
            yield item


def is_research(item):
    parts = item.name.upper().split(".")
    return parts[-1] in ("NC", "HDF5") and "".join(parts[1:3]) == PRODUCTS.get(item.platform)


def orbit_key(item):
    return item.platform, int(item.orbit) if item.orbit else item.start


def deduplicate(files):
    by_orbit = {}
    for item in files:
        key = orbit_key(item)
        if key not in by_orbit or by_orbit[key].name.startswith("1C-R."):
            by_orbit[key] = item
    return list(by_orbit.values())


def track_center_at(track):
    first, last = bounds(track)
    low, high = first - GRACE, last + GRACE
    return lambda t: track_center(track, min(max(t, low), high))


def overpass_time(result):
    return datetime.fromisoformat(result.overpass_utc.replace("Z", "+00:00"))


def track_bboxes(track, lower, upper, pad=0.5):
    first, last = bounds(track)
    start, end = max(lower, first - GRACE), min(upper, last + GRACE)
    if start > end:
        return []
    samples = []
    t = start
    while t < end:
        samples.append(track_center(track, t))
        t += timedelta(hours=1)
    samples.append(track_center(track, end))
    lats = [p[0] for p in samples]
    lons = [((p[1] + 180) % 360) - 180 for p in samples]
    south, north = max(-90.0, min(lats) - pad), min(90.0, max(lats) + pad)
    if max(lons) - min(lons) > 180:
        pos = [lon for lon in lons if lon >= 0]
        neg = [lon for lon in lons if lon < 0]
        boxes = []
        if pos:
            boxes.append((max(-180.0, min(pos) - pad), south, 180.0, north))
        if neg:
            boxes.append((-180.0, south, min(180.0, max(neg) + pad), north))
        return boxes
    west, east = min(lons) - pad, max(lons) + pad
    if west < -180.0:
        return [(west + 360.0, south, 180.0, north), (-180.0, south, min(180.0, east), north)]
    if east > 180.0:
        return [(max(-180.0, west), south, 180.0, north), (-180.0, south, east - 360.0, north)]
    return [(west, south, east, north)]


def cmr_entries(track, sensor, band):
    products = ["GPM_1C" + PRODUCTS[p] for p in sorted(CMR_PLATFORMS) if accepts(p, sensor, band)]
    if not products:
        return
    first, last = bounds(track)
    for box in track_bboxes(track, first, last):
        params = {"short_name[]": products, "temporal": f"{iso(first)},{iso(last)}",
                  "bounding_box": ",".join(f"{v:.4f}" for v in box), "page_size": 2000}
        page, received = 1, 0
        try:
            while True:
                url = CMR + "?" + urlencode(params, doseq=True)
                with urlopen(url, timeout=25) as response:
                    entries = json.load(response)["feed"]["entry"]
                    hits = getattr(response, "headers", {}).get("CMR-Hits")
                if not isinstance(entries, list):
                    raise ValueError("过境索引格式异常")
                yield from entries
                received += len(entries)
                more = received < int(hits) if hits is not None else len(entries) == params["page_size"]
                if not entries or not more:
                    break
                page += 1
                params["page_num"] = page
        except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
            print(f"NASA CMR 过境查询失败，保留已找到的候选：{error}", file=sys.stderr)


def scan_quad(polygon):
    """CMR stores one closed latitude/longitude ring per scan interval."""
    ring = polygon[0] if isinstance(polygon, list) and polygon else polygon
    if not isinstance(ring, str):
        return None
    try:
        coords = np.array(ring.split(), dtype=float).reshape(-1, 2)
    except ValueError:
        return None
    if len(coords) == 5 and np.array_equal(coords[0], coords[-1]):
        coords = coords[:-1]
    if len(coords) != 4 or not (np.abs(coords) <= [90, 360]).all():
        return None
    lat, lon = np.radians(coords.T)
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))


def scan_fraction(quads, k, center):
    """Project onto the storm tangent plane and locate the scan between opposite edges."""
    lat, lon = np.radians(center)
    s, c = np.sin(lat), np.cos(lat)
    u, v = np.sin(lon), np.cos(lon)
    basis = np.array([[-u, v, 0], [-s*v, -s*u, c], [c*v, c*u, s]])
    xyz = quads[k] @ basis.T
    # Reject the far hemisphere before the gnomonic projection.
    if np.any(xyz[:, 2] <= 0):
        return None
    xy = xyz[:, :2] / xyz[:, 2:] * 6371.0
    edges = np.roll(xy, -1, axis=0) - xy
    lengths = np.hypot(*edges.T)
    if np.any(lengths < 1e-6):
        return None
    # A convex footprint contains the origin if all signed edge distances agree.
    distances = (xy[:, 0]*edges[:, 1] - xy[:, 1]*edges[:, 0]) / lengths
    if distances.min() < -1.0 and distances.max() > 1.0:
        return None
    # Adjacent slice centres resolve scan direction regardless of ring winding/start.
    before = quads[k-1] if k else None
    after = quads[k+1] if k+1 < len(quads) else None
    if before is None and after is None:
        return 0.5
    delta = (after if after is not None else quads[k]) - (before if before is not None else quads[k])
    direction = delta.mean(axis=0) @ basis[:2].T
    midpoints = xy + edges/2
    axes = midpoints[2:] - midpoints[:2]
    along = axes @ direction
    i = int(np.argmax(np.abs(along) / np.maximum(np.hypot(*axes.T), 1e-6)))
    a, b = abs(distances[i]), abs(distances[i+2])
    if abs(along[i]) < 1e-8 or a+b < 1e-6:
        return 0.5
    return float((a if along[i] > 0 else b) / (a+b))


def cmr_time(entry, track, lower, upper):
    polygons = entry.get("polygons")
    if not isinstance(polygons, list) or not polygons:
        return None
    start, end = (datetime.fromisoformat(entry[key]) for key in ("time_start", "time_end"))
    if end <= start or end < lower or start > upper:
        return None
    quads = [scan_quad(p) for p in polygons]
    step = (end-start)/len(quads)
    for k, quad in enumerate(quads):
        middle = start + (k+0.5)*step
        if quad is None or not lower <= middle <= upper:
            continue
        fraction = scan_fraction(quads, k, track_center(track, middle))
        if fraction is not None:
            estimate = start + (k+fraction)*step
            minute = (estimate + timedelta(seconds=30)).replace(second=0, microsecond=0)
            return min(max(minute, start, lower), end, upper)


def cached_granules(cache, sensor, band, lower, upper):
    for path in cache.glob("1C*"):
        item = pps.parse_granule(path.name)
        if (item and accepts(item.platform, sensor, band) and item.start <= upper
                and item.end >= lower and path.is_file() and h5py.is_hdf5(path)):
            yield item


def list_pps(track, sensor, band, cache):
    first, last = bounds(track)
    lower, upper = first-GRACE, last+GRACE
    center_at = track_center_at(track)
    center = center_at(first)
    channel = "H" if band in LOW_BANDS else "PCT"
    radius = 100 if band in LOW_BANDS else 75
    found = {}
    files = cached_granules(cache, sensor, band, lower, upper)
    for item in sorted(files, key=lambda f: (f.name.startswith("1C-R."), f.name)):
        try:
            scene = read_scene(cache/item.name, channel, item.platform, band=band)
            hit = pps.measured(scene, center, channel, max(lower, item.start), min(upper, item.end),
                               center_at=center_at)
            del scene
        except READ_ERRORS:
            continue
        key = orbit_key(item)
        if hit and hit[0] <= radius and (key not in found or hit[0] < found[key][2]):
            found[key] = (hit[1], item, hit[0])

    for entry in cmr_entries(track, sensor, band):
        if not isinstance(entry, dict):
            continue
        try:
            item = pps.parse_granule(entry["producer_granule_id"])
            if (not item or item.platform not in CMR_PLATFORMS or not accepts(item.platform, sensor, band)
                    or orbit_key(item) in found):
                continue
            when = cmr_time(entry, track, max(lower, item.start), min(upper, item.end))
            if when is not None:
                found[orbit_key(item)] = (when, item, None)
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    recent = datetime.now(UTC) - timedelta(days=7)
    return [dict(utc=iso(when), sensor=item.platform, name=item.name,
                 source="PPS" if when >= recent else "PPS Research")
            for when, item, _ in sorted(found.values(), key=lambda r: (r[0], r[1].platform, r[1].name))]


def cmr_names(platform, center, lower, upper, *, track=None):
    base = dict(short_name="GPM_1C" + PRODUCTS[platform],
                temporal=f"{iso(lower)},{iso(upper)}",
                page_size=2000)
    if track is None:
        spatial = [dict(point=f"{center[1]},{center[0]}")]
    else:
        boxes = track_bboxes(track, lower, upper)
        spatial = ([dict(bounding_box=f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}") for w, s, e, n in boxes]
                   or [dict(point=f"{center[1]},{center[0]}")])
    found = set()
    for extra in spatial:
        query = urlencode({**base, **extra})
        with urlopen(CMR + "?" + query, timeout=25) as response:
            entries = json.load(response)["feed"]["entry"]
        found.update(entry["producer_granule_id"] for entry in entries if "producer_granule_id" in entry)
    return found


def by_time(item, ref):
    return max(item.start-ref, ref-item.end, timedelta(0)), abs(item.start+(item.end-item.start)/2-ref)


def research_candidates(center, sensor, band, ref, lower, upper, *, track=None):
    # An orbit starting before midnight may still cover the first scans of a day.
    day = (lower - timedelta(hours=2)).date()
    files = []
    while day <= upper.date():
        # Automatic search reconstructs the download directory from the start date.
        files.extend(f for f in research_day(day) if f.start.date() == day and accepts(f.platform, sensor, band)
                     and f.start <= upper and f.end >= lower)
        day += timedelta(days=1)
    selected, fallback = [], []
    for platform in sorted({f.platform for f in files}):
        group = [f for f in files if f.platform == platform]
        if platform not in CMR_PLATFORMS:
            fallback.extend(deduplicate(group))
            continue
        try:
            names = cmr_names(platform, center, lower, upper, track=track)
        except (OSError, HTTPException, ValueError, KeyError, TypeError):
            fallback.extend(deduplicate(group))
            continue
        if not names:
            continue
        cmr_keys = {orbit_key(p) for name in names if (p := pps.parse_granule(name)) is not None}
        for item in deduplicate(group):
            if item.name in names or orbit_key(item) in cmr_keys:
                selected.append(item)
    return [item for group in (selected, fallback) for item in sorted(group, key=lambda f: by_time(f, ref))]


@dataclass
class OrbitBudget:
    remaining: int = 6

    def allow(self):
        if not self.remaining:
            return False
        self.remaining -= 1
        return True


def research_overpass(center, sensor, band, channel, radius, ref, lower, upper, cache, budget,
                      *, track=None, center_at=None, max_delta=None):
    if not budget.remaining:
        raise ValueError("未找到有效亮温覆盖中心的过境，已达单次 6 轨下载上限。")
    cache.mkdir(parents=True, exist_ok=True)
    last_error = ""
    candidates = (research_candidates(center, sensor, band, ref, lower, upper, track=track)
                  if track is not None else research_candidates(center, sensor, band, ref, lower, upper))
    for item in candidates:
        if max_delta is not None and by_time(item, ref)[0] >= max_delta:
            continue
        path = cache / item.name
        if path.is_file() and h5py.is_hdf5(path):
            # Already measured during the local pass.
            continue
        if not budget.allow():
            break
        resource = f"/gpmdata/{item.start:%Y/%m/%d}/1C/{item.name}"
        try:
            pps.save_download(
                None, path, validate=h5py.is_hdf5,
                opener=lambda start=0, _r=resource: (
                    pps.pps_open(_r, research=True, start=start) if start > 0
                    else pps.pps_open(_r, research=True)),
            )
            scene = read_scene(path, channel, item.platform, band=band)
            hit = pps.measured(scene, center, channel, lower, upper, center_at=center_at)
            if hit and hit[0] <= radius:
                if max_delta is None or abs(hit[1] - ref) < max_delta:
                    return pps.Overpass(scene, [path], pps.scan_stamp(hit[1]), hit[0], "PPS Research")
            del scene
        except HTTPError as error:
            if error.code in (401, 403):
                raise ValueError("PPS Research 拒绝访问，请核对 PPS_EMAIL 和账号权限。") from error
            last_error = str(error)
        except READ_ERRORS as error:
            last_error = str(error)
    limit = "已达单次 6 轨下载上限。" if not budget.remaining else ""
    detail = f"最后一次读取失败：{last_error}" if last_error else ""
    raise ValueError("PPS Research 时段内未找到有效亮温覆盖中心的过境。" + limit + detail)


def cached_pps(cache, center, sensor, band, channel, radius, ref, lower, upper, *, center_at=None):
    files = []
    for path in cache.glob("1C*"):
        item = pps.parse_granule(path.name)
        if (item and accepts(item.platform, sensor, band) and item.start <= upper
                and item.end >= lower and path.is_file() and path.stat().st_size
                and (".RT-" in item.name.upper() or is_research(item))):
            files.append(item)
    segments = [f for f in files if pps.short_segment(f)]
    files = segments + deduplicate(f for f in files if not pps.short_segment(f))
    if not files:
        return
    attempts = [[f] for f in sorted(files, key=lambda f: by_time(f, ref))]
    try:
        result = pps.try_groups(attempts, files, cache, center, channel, band, lower, upper,
                                radius, cached=True, center_at=center_at)
    except ValueError:
        return
    if ".RT-" not in result.paths[0].name.upper():
        result.source = "PPS Research"
    return result


def selected_file(item, ref, band, cache):
    """Resolve one orbit against actual filenames without starting a proximity search."""
    key = orbit_key(item)
    margin = timedelta(minutes=11)

    def resolve(files):
        same = [f for f in files if orbit_key(f) == key]
        segments = [f for f in same if pps.short_segment(f)]
        whole = deduplicate(f for f in same if not pps.short_segment(f) and f.start <= ref <= f.end)
        covering = [f for f in segments if f.start <= ref <= f.end] + whole
        pool = [f for f in files if pps.short_segment(f)]
        return covering, pool

    # The listing may have measured several local versions and picked the closest.
    local = list(cached_granules(cache, item.platform, band,
                                 min(item.start, ref) - margin, max(item.end, ref) + margin))
    if item in local:
        chosen = item
        source = "PPS NRT" if ".RT-" in chosen.name.upper() else "PPS Research"
        pool = [f for f in local if pps.short_segment(f)]
        return chosen, cache/chosen.name, source, pool, False
    cached, pool = resolve(local)
    if cached:
        chosen = cached[0]
        source = "PPS NRT" if ".RT-" in chosen.name.upper() else "PPS Research"
        return chosen, cache/chosen.name, source, pool, False

    pps.pps_email()
    if ref >= datetime.now(UTC) - timedelta(days=7):
        try:
            nrt_files = pps.find_granules(item.platform,
                                          min(item.start, ref) - margin, max(item.end, ref) + margin,
                                          band=band)
        except (OSError, HTTPException, ValueError) as error:
            print(f"PPS NRT 目录查询失败，转查同轨 Research：{error}", file=sys.stderr)
        else:
            recent, pool = resolve(nrt_files)
            if recent:
                chosen = recent[0]
                cache.mkdir(parents=True, exist_ok=True)
                return chosen, pps.download(chosen, cache, validate=h5py.is_hdf5), "PPS NRT", pool, True

    for offset in (0, -1, 1):
        day = item.start.date() + timedelta(days=offset)
        research, _ = resolve(research_day(day))
        if research:
            chosen = research[0]
            cache.mkdir(parents=True, exist_ok=True)
            resource = f"/gpmdata/{day:%Y/%m/%d}/1C/{chosen.name}"
            path = pps.save_download(
                None, cache/chosen.name, validate=h5py.is_hdf5,
                opener=lambda start=0, _r=resource: (
                    pps.pps_open(_r, research=True, start=start) if start > 0
                    else pps.pps_open(_r, research=True)),
            )
            return chosen, path, "PPS Research", [], False
    raise ValueError(f"PPS 目录未找到与 {item.name} 同轨的文件，请改选相邻过境。")


def selected_pps(item, track, center, sensor, band, channel, radius, ref, lower, upper, cache, center_at,
                 *, choices=None):
    first, last = bounds(track)
    track_low, track_high = max(lower, first-GRACE), min(upper, last+GRACE)
    sel_low, sel_high = max(track_low, item.start), min(track_high, item.end)
    if not accepts(item.platform, sensor, band) or not sel_low <= ref <= sel_high:
        raise ValueError("指定的 PPS 过境与目标 UTC、路径、仪器或波段不符。")
    chosen, path, source, pool, remote = selected_file(item, ref, band, cache)
    if choices:
        scene, hit, band, channel, radius = locked_channel(path, item.platform, center, sel_low, sel_high,
                                                           choices, center_at=center_at)
    else:
        scene = read_scene(path, channel, item.platform, band=band)
        hit = pps.measured(scene, center, channel, sel_low, sel_high, center_at=center_at)
        if hit is None:
            raise ValueError("所选 PPS 过境在目标时段内无有效亮温像元或扫描时间，请改选相邻过境。")
    km, when = hit
    if km > radius:
        advice = "请改选相邻过境" if band in LOW_BANDS and radius >= 100 else "请改选相邻过境或调大 --width-km"
        raise ValueError(f"实测最近有效像元距台风中心 {km:.1f} km，超出当前覆盖阈值 {radius:g} km，{advice}。")
    paths = [path]
    if item.platform in SEGMENTED and pps.short_segment(chosen):
        extra = [f for f in pool if
                 (pps.adjacent(f, chosen) and (hit[1] - chosen.start).total_seconds() <= 120)
                 or (pps.adjacent(chosen, f) and (chosen.end - hit[1]).total_seconds() <= 120)]
        if extra:
            ordered = sorted([chosen, *extra], key=lambda f: f.start)
            paths = [path if f == chosen else (pps.download(f, cache, validate=h5py.is_hdf5) if remote else cache/f.name)
                     for f in ordered]
            del scene
            scene = concat_scenes([read_scene(p, channel, item.platform, band=band) for p in paths])
            joined_low = max(track_low, ordered[0].start)
            joined_high = min(track_high, ordered[-1].end)
            hit = pps.measured(scene, center, channel, joined_low, joined_high, center_at=center_at)
            if hit is None:
                raise ValueError("所选 PPS 过境在目标时段内无有效亮温像元或扫描时间，请改选相邻过境。")
            km, when = hit
            if km > radius:
                advice = "请改选相邻过境" if band in LOW_BANDS and radius >= 100 else "请改选相邻过境或调大 --width-km"
                raise ValueError(f"实测最近有效像元距台风中心 {km:.1f} km，超出当前覆盖阈值 {radius:g} km，{advice}。")
    return pps.Overpass(scene, paths, pps.scan_stamp(when), km, source)


def fetch_overpass(center, *, utc="latest", sensor="auto", window_hours=None, width_km=160.0,
                   channel="PCT", cache=pps.CACHE, band=89, track=None, number=None, overpass=None,
                   locked_specs=()):
    """Search cached observations, public crops, recent NRT and finally PPS Research."""
    cache = Path(cache)
    if overpass and (not track or utc == "latest"):
        raise ValueError("指定过境需要 --storm 和对应的 --utc。")
    if utc == "latest":
        # Live mode needs a fresh listing to discover passes newer than the cached one.
        return pps.fetch_overpass(center, utc=utc, sensor=sensor, window_hours=window_hours,
                                  width_km=width_km, channel=channel, cache=cache, band=band)
    choices = []
    if overpass and locked_specs:
        item = pps.parse_granule(overpass) or parse_crop(overpass)
        if item:
            for b, pol, width in [(band, channel, width_km), *locked_specs]:
                if not accepts(item.platform, sensor_key(sensor), b):
                    continue
                _, pol, limit = pps.search_settings(center, sensor, b, pol, width)
                if not any((b, pol) == c[:2] for c in choices):
                    choices.append((b, pol, limit))
    if choices:
        sensor = sensor_key(sensor)
        band, channel, radius = choices[0]
    else:
        sensor, channel, radius = pps.search_settings(center, sensor, band, channel, width_km)
    if track and window_hours is None:
        window_hours = 6
    ref, lower, upper = pps.time_window(utc, window_hours)
    center_at = track_center_at(track) if track is not None else None
    if overpass:
        granule = pps.parse_granule(overpass)
        if granule:
            return selected_pps(granule, track, center, sensor, band, channel, radius, ref, lower,
                                upper, cache, center_at, choices=choices)
        item = parse_crop(overpass)
        ident = storm_id(number)
        if (not item or item.when != ref or not accepts(item.platform, sensor, band)
                or (ident and item.storm != ident) or (number and not ident and not item.storm.startswith("WP"))):
            raise ValueError("指定的 TC PRIMED 过境与气旋、时刻、仪器或波段不符。")
        result = try_crops([item], track, number, cache, ref, lower, upper, channel, band, radius,
                           choices=choices)
        if not result:
            raise ValueError("所选 TC PRIMED 过境未通过路径或亮温覆盖核验，请选择其他过境。")
        return result

    local = []
    best_cached = None
    if track:
        local = list(crops(track, number, sensor, band, lower, upper, cache=cache))
        best_cached = try_crops(local, track, number, cache, ref, lower, upper, channel, band, radius)
    pps_cached = cached_pps(cache, center, sensor, band, channel, radius, ref, lower, upper, center_at=center_at)
    if pps_cached is not None:
        if best_cached is None or abs(overpass_time(pps_cached) - ref) < abs(overpass_time(best_cached) - ref):
            best_cached = pps_cached
    best_delta = abs(overpass_time(best_cached) - ref) if best_cached is not None else None
    if best_cached is not None and best_delta <= NEAR_CACHE:
        return best_cached

    if track:
        remote = list(crops(track, number, sensor, band, lower, upper))
        merged = list({c.name: c for c in (*local, *remote)}.values())
        if best_delta is not None:
            merged = [c for c in merged if abs(c.when - ref) < best_delta]
        if merged:
            result = try_crops(merged, track, number, cache, ref, lower, upper, channel, band, radius)
            if result and (best_delta is None or abs(overpass_time(result) - ref) < best_delta):
                return result

    budget = OrbitBudget()
    if ref >= datetime.now(UTC) - timedelta(days=7):
        try:
            nrt_kwargs = dict(utc=utc, sensor=sensor, window_hours=window_hours,
                              width_km=width_km, channel=channel, cache=cache, band=band,
                              budget=budget)
            if center_at is not None:
                nrt_kwargs["center_at"] = center_at
            result = pps.fetch_overpass(center, **nrt_kwargs)
            if best_delta is None or abs(overpass_time(result) - ref) < best_delta:
                return result
        except (OSError, HTTPException, ValueError) as error:
            if ref >= datetime.now(UTC):
                if best_cached is not None:
                    return best_cached
                raise
            print(f"近实时检索未命中，转查 PPS Research。{error}", file=sys.stderr)
    try:
        pps.pps_email()
    except ValueError as error:
        if best_cached is not None:
            return best_cached
        reason = "TC PRIMED 未找到可用过境。" if track else ""
        raise ValueError(reason + str(error)) from error
    try:
        return research_overpass(center, sensor, band, channel, radius, ref, lower, upper, cache, budget,
                                 track=track, center_at=center_at, max_delta=best_delta)
    except (OSError, HTTPException, ValueError):
        if best_cached is not None:
            return best_cached
        raise
