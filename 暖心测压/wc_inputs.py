"""拼接葵花 8/9 四通道历史帧，按需保留锚帧原生五通道亮温。"""
import bz2
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
import struct
from urllib.error import HTTPError
from xml.etree import ElementTree

import numpy as np

# cloud_inputs 在临时关闭字节码写入的保护下导入 hsd_inputs 和 zhuifeng_common。
from 云图制图 import cloud_inputs as ci, cloud_specs
from .wc_features import Crop

hsd = ci.hsd
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "缓存"
SIBLING_CACHES = (ROOT.parent / "云图制图" / "缓存", ROOT.parent / "自动德法" / "缓存")
RECORDS = ROOT / "记录"
DVORAK_RECORDS = ROOT.parent / "自动德法" / "记录"
HOUR = timedelta(hours=1)
MAX_SPEED_KMH = 65.
FEED_ERRORS = (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError,
               IndexError, OverflowError, EOFError, ElementTree.ParseError)
PLOTS = ROOT / "出图"
LAGS_MIN = (-300, -180, -60, -30, -10, 0)
H9DP_BANDS = (8, 9, 10, 16)
DIAG_BANDS = (8, 9, 10, 13, 16)
CROP_SIZE = 500
parse_utc = cloud_specs.parse_utc


def iso(t):
    return t.isoformat().replace("+00:00", "Z")


def validate_latlon(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 360):
        raise ValueError("经纬度须为有限数，纬度 -90…90，经度 -180…360")
    return lat, lon


def parse_track_arg(spec):
    points = []
    for item in spec.split(";"):
        if item.strip():
            t, lat, lon = item.split(",")
            points.append((parse_utc(t), *validate_latlon(lat, lon)))
    if not points:
        raise ValueError("路径为空，请填写 UTC,lat,lon")
    return sorted(points)


def track_points_from_replay(track_dict):
    try:
        points = [(parse_utc(p["utc"]), *validate_latlon(p["lat"], p["lon"]))
                  for p in track_dict["points"]]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("路径点需要 UTC 时间与经纬度") from exc
    if not points:
        raise ValueError("路径中没有有效定位")
    return sorted(points)


def interp_track(pts, dt):
    if dt <= pts[0][0]:
        return pts[0][1:]
    if dt >= pts[-1][0]:
        return pts[-1][1:]
    for (t0, la0, lo0), (t1, la1, lo1) in zip(pts, pts[1:]):
        if dt <= t1:
            f = (dt - t0) / (t1 - t0)
            lon = lo0 + f * ((lo1 - lo0 + 180) % 360 - 180)
            return la0 + f * (la1 - la0), (lon + 180) % 360 - 180


def _live_track(points, target):
    """只为实时初猜补到目标时刻，回放路径不经过这里。"""
    fixes = {t: (lat, lon) for t, lat, lon in points if target-24*HOUR <= t <= target}
    pts = sorted((t, *center) for t, center in fixes.items())
    if len(pts) < 2 or target - pts[-1][0] > 18*HOUR:
        return None
    last, lat, lon = pts[-1]
    if last == target:
        return pts
    # 尽量避开相邻高频定心的抖动。在末点切平面上反向投影前点。
    prev, prev_lat, prev_lon = next((p for p in reversed(pts[:-1]) if last-p[0] >= 1.5*HOUR), pts[0])
    east, north = hsd.local_xy(prev_lat, prev_lon, lat, lon)
    distance = math.hypot(east, north)
    if not math.isfinite(distance):
        return None
    scale = -1 / max((last-prev)/HOUR, distance/MAX_SPEED_KMH)
    # 逐个投影 150 s 扫描时刻，latest 回滚到更早的锚帧也能直接取点。
    step = timedelta(seconds=150)
    count = math.ceil((target-last)/step)
    times = [target-i*step for i in reversed(range(count))]
    factors = np.array([(t-last)/HOUR for t in times]) * scale
    lats, lons = hsd.xy_to_latlon(east*factors, north*factors, lat, lon)
    pts.extend((t, float(a), float(b)) for t, a, b in zip(times, lats, lons))
    return pts


def _measured_fixes(rows):
    # 对齐 center_fix.measured_rows，并只接受 dvorak_dt 实际写出的定心来源。
    for row in rows:
        if not isinstance(row, dict) or row.get("seeded") or row.get("interpolated"):
            continue
        inputs = row.get("inputs")
        source = row.get("center_source") or (inputs.get("center_source") if isinstance(inputs, dict) else None)
        if source not in ("ir_eye", "ascat_llcc", "mw_archer", "vis_cloud_motion"):
            continue
        if row.get("backfilled") and source != "ir_eye":
            continue
        center = row.get("center")
        if not (isinstance(center, list) and len(center) == 2 and
                all(type(v) in (float, int) and abs(v) <= limit for v, limit in zip(center, (90, 180)))):
            continue
        try:
            yield parse_utc(row["utc"]), *center
        except (KeyError, ValueError, AttributeError, OverflowError):
            continue


def _english_name(name):
    return hsd.storm_name(re.sub(r"[-_\s]+", "", name or ""))


def _active_number(source, token, observed):
    # 共享解析器已为 12S / 12P 处理跨年季节，短前缀 SH12 同理。
    token = str(token).upper()
    if source == "JTWC" and re.fullmatch(r"SH\d{2}", token):
        token = token[2:] + "S"
    return hsd.active_number(source, token, observed)


def _local_track(number, name, observed, target):
    candidates = []
    for path in DVORAK_RECORDS.glob("*.json"):
        token, _, suffix = path.stem.replace("_", "-").partition("-")
        # JMA 与 JTWC 的序号独立，跨机构只用同名且近期的记录。
        agency = "JMA" if re.fullmatch(r"T?(?:\d{4}|\d{6})", token.upper()) else "JTWC"
        code = _active_number(agency, token, observed)
        exact = code is not None and code[:3] == number[:3]
        if not exact:
            if code and {code.basin, number.basin} != {"", "wp"}:
                continue
            if not name or name != _english_name(suffix if code else path.stem):
                continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(rows, list):
            fixes = [p for p in _measured_fixes(rows) if target-24*HOUR <= p[0] <= target]
            if fixes:
                candidates.append((exact, max(fixes)[0], fixes))
    for _, _, fixes in sorted(candidates, reverse=True):
        pts = _live_track(fixes, target)
        if pts:
            return pts


def jma_analyses(payload):
    """解析 bosai forecast.json 的带时标实况，排除推定和预报。"""
    for row in payload if isinstance(payload, list) else [payload]:
        part = row.get("part")
        if isinstance(part, dict):
            part = part.get("en") or part.get("jp")
        if part is None and row.get("advancedHours") == 0:
            part = "analysis"
        if str(part).lower() not in ("a", "analysis", "実況") or row.get("advancedHours", 0) != 0:
            continue
        time = row.get("time") or row.get("validTime") or row.get("validtime")
        if isinstance(time, dict):
            time = time.get("UTC") or time.get("JST")
        try:
            yield parse_utc(time), *validate_latlon(*row["center"])
        except (KeyError, ValueError, AttributeError, TypeError, OverflowError):
            continue


def active_feed(url):
    """仅为暖心菜单适配 bosai 双语字段，沿用共享的活跃列表与盘内过滤。"""
    body = hsd.read_feed(url)
    if url.startswith(hsd.JMA_BASE) and url.endswith("/forecast.json"):
        t, lat, lon = max(jma_analyses(json.loads(body)))
        return json.dumps(dict(part="a", time=iso(t), center=[lat, lon]))
    if url.startswith(hsd.JMA_BASE) and url.endswith("/specifications.json"):
        specs = json.loads(body)
        title = specs[0] if isinstance(specs, list) else specs
        name = title.get("name")
        if isinstance(name, dict):
            title["name"] = name.get("en") or name.get("jp", "")
        return json.dumps(title)
    return body


def _jma_xml_fix(body, code):
    root = ElementTree.fromstring(body)
    for info in root.findall(".//{*}MeteorologicalInfo"):
        t = info.find("{*}DateTime[@type='実況']")
        if t is None or info.findtext(".//{*}TyphoonNamePart/{*}Number") != code:
            continue
        for coord in info.findall(".//{*}Coordinate"):
            match = re.fullmatch(r"([+-]\d{1,2}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)/", coord.text or "")
            if match:
                return parse_utc(t.text), *validate_latlon(*match.groups())


def _jma_track(number, target, active_fix):
    # bosai 轨迹折线可能仅有坐标，不能假定等间隔。用 JMA VPTW 实况电文补时间轴。
    pts = [active_fix]
    targets = json.loads(hsd.read_feed(hsd.JMA_BASE + "targetTc.json"))
    for item in targets:
        if str(item.get("typhoonNumber")) != number.code:
            continue
        code = item.get("tcCode") or item["tropicalCyclone"]
        if re.fullmatch(r"[\w-]+", str(code)):
            body = hsd.read_feed(f"{hsd.JMA_BASE}{code}/forecast.json")
            pts.extend(jma_analyses(json.loads(body)))
            break
    if len({t for t, *_ in pts if target-24*HOUR <= t <= target}) >= 2:
        return pts
    base = "https://www.data.jma.go.jp/developer/xml/"
    feed = ElementTree.fromstring(hsd.read_feed(base + "feed/extra_l.xml"))
    for entry in feed.findall("{*}entry"):
        link = entry.find("{*}link")
        filename = link.get("href", "").split("/")[-1] if link is not None else ""
        if not re.fullmatch(r"\d+_\d+_VPTW6[0-5]_\d+\.xml", filename):
            continue
        if not target-24*HOUR <= parse_utc(entry.findtext("{*}updated")) <= target + HOUR:
            continue
        try:
            fix = _jma_xml_fix(hsd.read_feed(base + "data/" + filename), number.code)
        except FEED_ERRORS:
            continue
        if fix:
            pts.append(fix)
            if target-24*HOUR <= fix[0] <= target-12*HOUR and len({p[0] for p in pts}) >= 3:
                break
    return pts


def resolve_active_track(active, target, *, offline=False):
    """实时活跃气旋专用。只访问本地定心记录及官方定位，不探测卫星。"""
    center = validate_latlon(*active["center"])
    fallback = [(target, *center)], "manual_center"
    source = active["source"].upper()
    observed = parse_utc(active["utc"])
    number = _active_number(source, active["id"], observed)
    if (source not in ("JMA", "JTWC", "NHC") or not number
            or number.number == "00" or number.number.startswith("9")):
        return fallback
    pts = _local_track(number, _english_name(active.get("name")), observed, target)
    if pts:
        return pts, "dvorak_local"
    if not offline:
        try:
            if source == "JMA":
                fixes = _jma_track(number, target, (observed, *center))
            else:
                deck = hsd.jtwc_track(*number)
                fixes = track_points_from_replay(deck)
            pts = _live_track(fixes, target)
            if pts:
                return pts, "bulletin_" + source.lower()
        except FEED_ERRORS:
            pass
    return fallback


def inspect_track(track_dict):
    pts = track_points_from_replay(track_dict)
    disk = [t for t, lat, lon in pts if hsd.uses_hsd(t, lat, lon)]
    example = None
    if disk:
        mid = disk[0] + (disk[-1] - disk[0]) / 2
        example = iso(mid if hsd.on_disk(*interp_track(pts, mid)) else disk[len(disk)//2])
    return dict(storm=track_dict.get("storm", ""), start_utc=iso(pts[0][0]), end_utc=iso(pts[-1][0]),
                disk_start_utc=iso(disk[0]) if disk else None, disk_end_utc=iso(disk[-1]) if disk else None,
                example_utc=example, track=track_dict)


def read_mid_mjd(path):
    with (bz2.open if str(path).lower().endswith(".bz2") else open)(path, "rb") as f:
        start, end = struct.unpack_from("<2d", f.read(62), 46)
    return (start + end) / 2


def calibrate_kelvin(counts, meta):
    return hsd.calibrate(counts, meta) + 273.15


def _project_finite(lat, lon, meta=None):
    line, col = hsd.project(lat, lon, meta or hsd.NOMINAL)
    if not (math.isfinite(line) and math.isfinite(col)):
        raise ci.MissingScan("目标坐标位于葵花可视圆盘外")
    return float(line), float(col)


def crop_origin(meta, lat, lon):
    line, col = _project_finite(lat, lon, meta)
    return math.floor(col - 1 + 0.5) - CROP_SIZE // 2, math.floor(line - 1 + 0.5) - CROP_SIZE // 2


def _fldk_segments(track_pts, t):
    _, y0 = crop_origin(None, *interp_track(track_pts, t))
    return list(range(max(0, y0)//550 + 1, min(5499, y0+499)//550 + 2))


def _read_caches(cache_dir):
    root = Path(cache_dir)
    return (root, *SIBLING_CACHES) if root.resolve() == CACHE.resolve() else (root,)


def _check_download_cache(cache_dir):
    # 显式 --cache 或目录链接也不能把下载写到只读来源。
    root = Path(cache_dir).resolve()
    if any(root.is_relative_to(directory.resolve()) for directory in SIBLING_CACHES):
        raise ValueError("云图制图和自动德法的缓存只供读取，请更换 --cache 或使用 --offline")


def _cached(cache_dir, name):
    for directory in _read_caches(cache_dir):
        path = directory / name
        for candidate in (path, path.with_suffix("")):
            if candidate.is_file():
                return candidate
    return Path(cache_dir) / name


def _local_fldk_scene(t, bands, segs, cache, *, offline=True):
    """先按波段找整盘或分段，在线时仅向主缓存补齐缺口。"""
    scene = ci.Scene(t, "FLDK", ci.satellite(t))
    missing = {}
    parts = {}
    for b in bands:
        full = _cached(cache, ci.filename(t, b, "FLDK"))
        if full.is_file():
            scene.files[b] = [full]
            continue
        parts[b] = {s: _cached(cache, ci.filename(t, b, "FLDK", s)) for s in segs}
        absent = [s for s, p in parts[b].items() if not p.is_file()]
        if absent and offline:
            return None
        if absent:
            missing[b] = absent
    if missing:
        _check_download_cache(cache)
        if len(missing) == len(bands) and all(v == segs for v in missing.values()):
            return ci.fetch_fldk(t, bands, segs, cache)
        fetched = ci.fetch_fldk(t, tuple(missing), missing, cache)
        for b, absent in missing.items():
            paths = fetched.files[b]
            if len(paths) == 1 and "_S0101." in paths[0].name:
                scene.files[b] = paths
            else:
                parts[b].update(zip(absent, paths, strict=True))
    scene.files = {b: scene.files[b] if b in scene.files else [parts[b][s] for s in segs]
                   for b in bands}
    return scene


def _covers(scene, center, bands):
    for b in bands:
        if not scene.files.get(b):
            return False
        headers = [ci.read_hsd_header(p) for p in scene.files[b]]
        if any(h["band_num"] != b for h in headers):
            return False
        if scene.mode == "Target":
            if not ci.target_covers(headers[0], center, 360):
                return False
        else:
            m = headers[0]
            _, y0 = crop_origin(m, *center)
            # 允许小尺寸整图和盘缘留空，分段扫描不能在裁窗中间断开。
            size = m["lines"]
            first = max(0, y0) // size + 1
            last = min(m["total_segments"] * size - 1, y0+499) // size + 1
            if first > last or not set(range(first, last+1)).issubset(h["segment_num"] for h in headers):
                return False
    return True


def _target_times(utc, *, single_slot=False, offline=False):
    base = ci.slot(utc)
    if offline or single_slot:
        for i in range(int((utc - base).total_seconds()) // 150, -1, -1):
            yield base + timedelta(seconds=150 * i), f"R30{i+1}"
        return
    scan = base + timedelta(seconds=150 * (int((utc - base).total_seconds()) // 150))
    for i in range(4):
        t = scan - timedelta(seconds=150 * i)
        if t < ci.START:
            break
        yield t, ci._target_area(t)


def _target(utc, track_pts, bands, cache, offline, *, single_slot=False):
    listings = {}
    for t, area in _target_times(utc, single_slot=single_slot, offline=offline):
        center = interp_track(track_pts, t)
        _project_finite(*center)
        local = ci.Scene(t, "Target", ci.satellite(t))
        for b in bands:
            path = _cached(cache, ci.filename(t, b, area))
            if path.is_file():
                local.files[b] = [path]
        if offline and len(local.files) != len(bands):
            continue
        if local.files and not _covers(local, center, local.files):
            continue
        if len(local.files) == len(bands):
            return local
        _check_download_cache(cache)
        slot = ci.slot(t)
        if slot not in listings:
            listings[slot] = ci.list_slot(slot, "Target")
        missing = tuple(b for b in bands if b not in local.files) if local.files else bands
        scene = ci._target(t, listings[slot], center, missing, 360, cache)
        if scene:
            if local.files:
                scene.files.update(local.files)
                scene.files = {b: scene.files[b] for b in bands}
            return scene


def fetch_ahi_scene(utc, track_pts, bands, cache_dir, *, offline=False, local_scenes=None,
                    no_target=False, single_slot=False):
    ci.satellite(utc)
    _project_finite(*interp_track(track_pts, utc))
    if local_scenes is not None:
        floor = max(ci.START, ci.slot(utc))
        for scene in sorted(local_scenes, key=lambda s: (s.utc, s.mode == "Target"), reverse=True):
            if not floor <= scene.utc <= utc or scene.satellite not in ("H08", "H09"):
                continue
            if no_target and scene.mode != "FLDK":
                continue
            center = interp_track(track_pts, scene.utc)
            if hsd.on_disk(*center) and _covers(scene, center, bands):
                return scene
    else:
        if not no_target:
            scene = _target(utc, track_pts, bands, cache_dir, offline, single_slot=single_slot)
            if scene:
                return scene
        base = ci.slot(utc)
        for t in ((base,) if (offline or single_slot) else (base, base - timedelta(minutes=10))):
            if t < ci.START:
                break
            segs = _fldk_segments(track_pts, t)
            try:
                scene = _local_fldk_scene(t, bands, segs, cache_dir, offline=offline)
                if scene:
                    return scene
            except HTTPError as exc:
                if exc.code not in (403, 404):
                    raise
    raise ci.MissingScan(f"{iso(utc)} 缺少覆盖目标的葵花扫描或所需波段")


def is_slot_cached(utc, center, track_pts, cache_dir, *, no_target=False):
    pts = track_pts or [(utc, *validate_latlon(*center))]
    try:
        fetch_ahi_scene(utc, pts, DIAG_BANDS, cache_dir, offline=True, no_target=no_target)
        return True
    except (ValueError, OSError, EOFError):
        return False


def relocated_latlon(scene, lat, lon, wc_x, wc_y, *, meta=None):
    """反解 hsd.project，取扫描射线与参考椭球靠近卫星的交点。"""
    m = meta if meta is not None else ci.read_hsd_header(scene.files[8][0])
    x0, y0 = crop_origin(m, lat, lon)
    a = math.radians((wc_x + x0 + 1 - m["COFF"]) * 65536 / m["CFAC"])
    b = math.radians((wc_y + y0 + 1 - m["LOFF"]) * 65536 / m["LFAC"])
    u, v, w = math.cos(a)*math.cos(b), math.sin(a)*math.cos(b), -math.sin(b)
    q = (m["req"] / m["rpol"])**2
    rs = m["rs"]
    k = u*u + v*v + q*w*w
    disc = (rs*u)**2 - k*(rs*rs - m["req"]**2)
    if disc < 0:
        raise ci.MissingScan("重定位眼心超出葵花圆盘")
    d = (rs*u - math.sqrt(disc)) / k
    x, y, z = rs-d*u, d*v, d*w
    lon = m["sub_lon"] + math.degrees(math.atan2(y, x))
    return math.degrees(math.atan2(q*z, math.hypot(x, y))), (lon+180) % 360 - 180


@dataclass
class AnchorTile:
    meta: dict
    x0: int
    y0: int
    bt_c: np.ndarray  # 原生行序，浮点摄氏度，供球面诊断和极坐标分位数共用


def _paste(path, band, dest, ok, x0, y0, tile=None):
    # 整盘单文件可达 60 MB，预分配后直接解压，定标只处理裁窗交集。
    m = ci.read_hsd_header(path)
    if m["band_num"] != band or max(m["lines"], m["columns"]) > 5500:
        raise ValueError(f"HSD 波段或尺寸错误 {path}")
    data = bytearray(m["header_size"] + 2*m["lines"]*m["columns"])
    with (bz2.open if str(path).lower().endswith(".bz2") else open)(path, "rb") as f:
        view = memoryview(data)
        for pos in range(0, len(data), ci.CHUNK):
            chunk = view[pos:pos+ci.CHUNK]
            if f.readinto(chunk) != len(chunk):
                raise ValueError(f"HSD 文件截断 {path}")
        if f.read(1):
            raise ValueError(f"HSD 长度错误 {path}")
    m, counts = hsd.parse_hsd(data)
    row = m["first_line"] - 1
    left, top = max(x0, 0), max(y0, row)
    right, bottom = min(x0+500, m["columns"]), min(y0+500, row+m["lines"])
    if left >= right or top >= bottom:
        return None
    pixels = counts[top-row:bottom-row, left:right]
    sl = np.s_[top-y0:bottom-y0, left-x0:right-x0]
    if tile is not None:
        nav = ("sub_lon", "CFAC", "LFAC", "COFF", "LOFF", "rs", "req", "rpol")
        if any(m[k] != tile.meta[k] for k in nav):
            raise ValueError("锚帧各波段导航参数不一致")
        tile.bt_c[DIAG_BANDS.index(band)][sl] = ci._calibrate(pixels, m)
    if dest is not None:
        bt = calibrate_kelvin(pixels, m)
        good = np.isfinite(bt)
        ok[sl] = good
        dest[sl][good] = np.rint(bt[good].astype(np.float32)*100 - 15000).clip(-32768, 32767).astype(np.int16)
    start, end = struct.unpack_from("<2d", data, 46)
    return 0.5 * (start + end)


def stitch_500_crop(scene, lat, lon, *, keep_b5=False):
    meta = ci.read_hsd_header(scene.files[8][0])
    x0, y0 = crop_origin(meta, lat, lon)
    valid = np.ones((CROP_SIZE, CROP_SIZE), bool)
    temp = np.full((4, *valid.shape), 10000, np.int16)
    tile = AnchorTile(meta, x0, y0, np.full((5, *valid.shape), np.nan, np.float32)) if keep_b5 else None
    mid_mjds = []
    for plane, band in zip(temp, H9DP_BANDS):
        ok = np.zeros_like(valid)
        mids = []
        for path in scene.files[band]:
            mid = _paste(path, band, plane, ok, x0, y0, tile)
            if mid is not None:
                mids.append(mid)
        if not mids:
            raise ValueError(f"B{band:02d} 与目标窗口无交集")
        valid &= ok
        mid_mjds.append(float(np.mean(mids)))
    temp[:, ~valid] = 10000
    minutes = float(np.mean(mid_mjds) * 1440)
    if not (math.isfinite(minutes) and minutes > 0):
        minutes = scene.utc.timestamp()/60 + 40587*1440
    crop = Crop(temp, valid, 250.0, 250.0, minutes)
    if keep_b5:
        # B13 不参与四通道掩码与扫描中点时间。
        for path in scene.files[13]:
            _paste(path, 13, None, None, x0, y0, tile)
        return crop, tile
    return crop


@dataclass
class ScanFrame:
    lag: int
    scene: ci.Scene
    lat: float
    lon: float
    minutes: float
    crop: Crop
    tile: AnchorTile | None = None


def unique_frames(frames):
    kept = []
    for f in sorted(frames, key=lambda f: abs(f.lag)):
        if not any(f.scene.utc == k.scene.utc or abs(f.minutes-k.minutes) < .5 for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: f.minutes)


def _minute(scene):
    mid = read_mid_mjd(scene.files[8][0])
    return mid * 1440 if math.isfinite(mid) and mid > 0 else scene.utc.timestamp()/60 + 40587*1440


def prepare_frames(target_utc, track_pts, cache_dir, *, offline=False, enforce_window=True,
                   local_scenes=None, no_target=False, crops=None, latest=False, keep_b5=False):
    margin = timedelta(minutes=60)

    def inside(t):
        return not enforce_window or track_pts[0][0]-margin <= t <= track_pts[-1][0]+margin

    if not inside(target_utc):
        raise ValueError("目标时间超出路径 ±60 min 窗口")
    ci.satellite(target_utc)
    _project_finite(*interp_track(track_pts, target_utc))
    anchor = target_utc
    frames = []
    for lag in reversed(LAGS_MIN):
        t = anchor + timedelta(minutes=lag)
        if t < ci.START or not inside(t):
            continue
        rolling = latest and lag == 0 and not offline and local_scenes is None
        for i in range(18 if rolling else 1):
            probe = t if not i else ci.slot(t) - timedelta(minutes=10*i) + timedelta(seconds=450)
            if not inside(probe) or probe < ci.START:
                break
            try:
                scene = fetch_ahi_scene(probe, track_pts, DIAG_BANDS if not lag else H9DP_BANDS,
                                        cache_dir, offline=offline, local_scenes=local_scenes,
                                        no_target=no_target, single_slot=rolling)
            except ci.MissingScan:
                if not lag and not rolling:
                    raise
                continue
            if scene.utc > probe or not inside(scene.utc):
                continue
            if not lag:
                anchor = scene.utc
            if any(f.scene.utc == scene.utc for f in frames):
                break
            lat, lon = interp_track(track_pts, scene.utc)
            key = (scene.utc, scene.mode, lat, lon)
            need_tile = keep_b5 and lag == 0
            crop, tile = crops.get(key, (None, None)) if crops is not None else (None, None)
            if crop is None or (need_tile and tile is None):
                if need_tile:
                    crop, tile = stitch_500_crop(scene, lat, lon, keep_b5=True)
                else:
                    crop = stitch_500_crop(scene, lat, lon)
                if crops is not None:
                    if key not in crops and len(crops) >= 8:
                        crops.pop(next(iter(crops)))
                    crops[key] = crop, tile
            minutes = crop.minutes if math.isfinite(crop.minutes) and crop.minutes > 0 else _minute(scene)
            if not lag:
                origin = minutes
            if not lag or minutes < origin:
                frames.append(ScanFrame(lag, scene, lat, lon, minutes, replace(crop, minutes=minutes),
                                        tile if need_tile else None))
            break
        if not frames:
            raise ci.MissingScan(f"{iso(t)} 无可用的目标扫描（不接受未来帧或路径窗外帧）")
    return unique_frames(frames)


def _sample_native_tile(tile, mode, grid):
    m = tile.meta
    line, col = hsd.project(*grid, m)
    y, x = line - 1 - tile.y0, col - 1 - tile.x0
    valid = (y >= 0) & (y < CROP_SIZE) & (x >= 0) & (x < CROP_SIZE)
    valid &= (col >= 1) & (col <= m["columns"])
    if mode == "Target" or m["lines"] == 5500:
        valid &= (line >= m["first_line"]) & (line <= m["first_line"] + m["lines"] - 1)
    indices = np.flatnonzero(valid)
    samples = {}
    for band, plane in zip(DIAG_BANDS, tile.bt_c):
        values = np.zeros(y.size, np.float32)
        weights = np.zeros_like(values)
        ci.accumulate_tile(plane, indices, y[valid], x[valid], values, weights)
        values[weights == 0] = np.nan
        np.divide(values, weights, out=values, where=weights > 0)
        samples[band] = values.reshape(y.shape)
    return samples


def sample_eye_diagnostics(scene, lat, lon, *, tile=None):
    y, x = np.mgrid[-60:61:2, -60:61:2]
    grid = hsd.xy_to_latlon(x, y, lat, lon)
    radius = np.hypot(x, y)
    eye = radius <= 16
    cdo = (radius >= 30) & (radius <= 60)

    def pct(a, q):
        a = a[np.isfinite(a)]
        return float(np.percentile(a, q)) if a.size else None

    values = (_sample_native_tile(tile, scene.mode, grid) if tile is not None else
              {b: ci.sample_band_bilinear(scene.files[b], *grid) for b in DIAG_BANDS})
    p = {b: pct(a[eye], 95) for b, a in values.items()}
    ir = values[13]
    ir_eye = ir[eye]
    ir_eye = ir_eye[np.isfinite(ir_eye)]
    peak, cold = (float(ir_eye.max()) if ir_eye.size else None), pct(ir[cdo], 10)
    warm_pixels = int(np.count_nonzero(ir_eye > 0)) if ir_eye.size else None

    def diff(a, b):
        return a-b if a is not None and b is not None else None

    return dict({f"b{b:02d}_p95_c": v for b, v in p.items()}, b13_max_c=peak,
                eye_pixels_gt_0c=warm_pixels, cdo_b13_p10_c=cold,
                b13_eye_minus_cdo_k=diff(peak, cold), b09_minus_b08_k=diff(p[9], p[8]),
                b13_minus_b08_k=diff(p[13], p[8]), b13_minus_b16_k=diff(p[13], p[16]))


def sample_b13_cutout(scene, lat, lon, half_km=120.0, side=480):
    dx = (2.0 * half_km) / side
    axis = (np.arange(side) - (side - 1) / 2.0) * dx
    grid_lat, grid_lon = hsd.xy_to_latlon(axis[None, :], -axis[:, None], lat, lon)
    return ci.sample_band_bilinear(scene.files[13], grid_lat, grid_lon)


def classify_quality(obs):
    if obs.get("sealed_anchor"):
        return "Poor"
    t16, t10 = obs.get("ahi_eye_b16_p97_c"), obs.get("ahi_eye_b10_p97_c")
    if any(v is None or not math.isfinite(v) for v in (t16, t10)):
        return "Poor"
    mean = (t16 + t10) / 2
    grade = "Good" if mean >= -7.5 else "Fair" if mean >= -21.5 else "Poor"
    if "b13_max_c" in obs:
        peak = obs["b13_max_c"]
        contrast = obs.get("b13_eye_minus_cdo_k")
        if contrast is None and peak is not None and obs.get("cdo_b13_p10_c") is not None:
            contrast = peak - obs["cdo_b13_p10_c"]
        if any(v is None or not math.isfinite(v) for v in (peak, contrast)):
            return "Poor"
        if peak < -20 or contrast < 40:
            return "Poor"
        pixels = obs.get("eye_pixels_gt_0c")
        vza, p95 = obs.get("vza_deg"), obs.get("b13_p95_c")
        if (grade == "Fair" and peak >= 5 and contrast >= 75 and pixels is not None and pixels >= 16
                and (vza is None or 0 <= vza <= 35)):
            grade = "Good"
        elif grade == "Poor" and contrast >= 55 and (peak >= -5 or (p95 is not None and peak-p95 >= 10)):
            grade = "Fair"
    return "Fair" if grade == "Good" and obs.get("degraded_history") else grade
