"""Himawari AHI HSD 窗口读取与多卫星共用的插值、场景、下载缓存。"""
import bz2
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from http.client import HTTPException
import math
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "缓存"
START = datetime(2015, 7, 7, tzinfo=UTC)
SWITCH = datetime(2022, 12, 13, 5, tzinfo=UTC)
CHUNK = 256 * 1024
_worker = threading.local()

# hsd_inputs 本身使用同目录绝对导入。避免在只读源目录生成字节码。
_previous = sys.dont_write_bytecode
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent / "自动德法"))
sys.path.insert(0, str(ROOT.parent))
try:
    import hsd_inputs as hsd
    from zhuifeng_common import DownloadProgress, font, open_preview, split_dragged_paths
finally:
    del sys.path[:2]
    sys.dont_write_bytecode = _previous


def solar_zenith_grid(lat, lon, dt_utc):
    """Meeus 太阳视黄经、真黄赤交角与均时差。几何天顶角不加大气折射。"""
    dt = dt_utc.astimezone(UTC) if dt_utc.tzinfo else dt_utc.replace(tzinfo=UTC)
    jd = dt.timestamp() / 86400 + 2440587.5
    t = (jd + 69.184 / 86400 - 2451545) / 36525  # TT, AHI 时代
    rad = math.radians
    L = rad((280.46646 + t * (36000.76983 + 0.0003032 * t)) % 360)
    M = rad(357.52911 + t * (35999.05029 - 0.0001537 * t))
    C = ((1.914602 - t * (0.004817 + 0.000014 * t)) * math.sin(M)
         + (0.019993 - 0.000101 * t) * math.sin(2*M) + 0.000289 * math.sin(3*M))
    omega = rad(125.04 - 1934.136 * t)
    nutation = -0.00478 * math.sin(omega)
    apparent = L + rad(C - 0.00569 + nutation)
    eps = rad(23 + (26 + (21.448 - t*(46.815 + t*(0.00059 - t*0.001813))) / 60) / 60
              + 0.00256 * math.cos(omega))
    decl = math.asin(math.sin(eps) * math.sin(apparent))
    ra = math.atan2(math.cos(eps) * math.sin(apparent), math.cos(apparent))
    eq = L - rad(0.0057183) - ra + rad(nutation) * math.cos(eps)
    minutes = dt.hour*60 + dt.minute + (dt.second + dt.microsecond / 1e6)/60
    hour = np.radians(np.asarray(lon, dtype=float) + minutes/4 - 180) + eq
    phi = np.radians(np.asarray(lat, dtype=float))
    mu = np.sin(phi)*math.sin(decl) + np.cos(phi)*math.cos(decl)*np.cos(hour)
    return np.degrees(np.arccos(np.clip(mu, -1, 1)))


def solar_zenith(lat, lon, dt_utc):
    return float(solar_zenith_grid(lat, lon, dt_utc))


def _compressed(path):
    return str(path).lower().removesuffix(".part").endswith(".bz2")


def _stream(path):
    return bz2.BZ2File(path) if _compressed(path) else open(path, "rb")


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("HSD 文件截断")
    return data


def read_hsd_header(path):
    """只解析 11 个头块，返回一基行列的投影与定标元数据。"""
    if _compressed(path):
        with open(path, "rb") as raw:
            if raw.read(3) != b"BZh":
                raise ValueError("无效的 BZh 文件头")
    blocks = {}
    size = 0
    with _stream(path) as stream:
        for index in range(1, 12):
            fmt = "<BI" if index == 10 else "<BH"
            prefix = _read(stream, struct.calcsize(fmt))
            ident, length = struct.unpack(fmt, prefix)
            if ident != index or not len(prefix) <= length <= 4 * 1024**2:
                raise ValueError(f"HSD 块 {index} 无效")
            blocks[index] = prefix + _read(stream, length - len(prefix))
            size += length
    m = dict(header_size=size)

    def read(block, offset, fmt, names):
        try:
            values = struct.unpack_from("<" + fmt, blocks[block], offset)
        except struct.error as exc:
            raise ValueError(f"HSD 块 {block} 过短") from exc
        m.update(zip(names.split(), values, strict=True))

    if len(blocks[1]) >= 54:
        read(1, 6, "16s", "satellite")
        read(1, 38, "4s2sHd", "area sub_area timeline start_mjd")
        for key in ("satellite", "area", "sub_area"):
            m[key] = m[key].decode("ascii", errors="replace").strip(" \0")
    read(2, 3, "3H", "bits columns lines")
    read(3, 3, "dIIff3d", "sub_lon CFAC LFAC COFF LOFF rs req rpol")
    read(5, 3, "HdHHH2d", "band_num central_wavelength valid_bits count_error count_outside gain constant")
    if m["band_num"] <= 6:
        read(5, 35, "d", "albedo_coeff")
    else:
        read(5, 35, "3d", "c0 c1 c2")
        read(5, 83, "3d", "c h k")
    read(7, 3, "BBH", "total_segments segment_num first_line")
    if (m["bits"] != 16 or not 1 <= m["band_num"] <= 16
            or not m["lines"] or not m["columns"] or not m["first_line"]):
        raise ValueError("仅支持有效行列的 16 bit HSD B01–16")
    return m


def _calibrate(counts, m):
    bad = (counts >= 65534) | (counts == m["count_error"]) | (counts == m["count_outside"])
    rad = counts.astype(np.float32)
    rad *= m["gain"]
    rad += m["constant"]
    if m["band_num"] <= 6:
        rad[bad | (rad < 0)] = np.nan
        rad *= m["albedo_coeff"]
        return rad
    rad[bad | (rad <= 0)] = np.nan
    wave = m["central_wavelength"] * 1e-6
    c, h, k = m["c"], m["h"], m["k"]
    # 先在标量中合并常数，避免普朗克常数在 float32 中参与幂运算。
    np.divide(2*h*c*c / (wave**5 * 1e6), rad, out=rad)
    np.log1p(rad, out=rad)
    np.divide(h*c / (k*wave), rad, out=rad)
    return (m["c0"] - 273.15) + rad * (m["c1"] + m["c2"]*rad)


def _tiles(path, m, r0, r1, c0, c1):
    """顺序流式跳行，分块截列。即便包围盒覆盖整段，也不持有整段。"""
    stride = m["columns"] * 2
    offset = m["header_size"] + r0 * stride
    with _stream(path) as stream:
        if _compressed(path):
            while offset:
                n = min(CHUNK, offset)
                _read(stream, n)
                offset -= n
        else:
            stream.seek(offset)
        for start in range(r0, r1, 256):
            rows = min(256, r1 - start)
            buf = _read(stream, rows * stride)
            cropped = np.frombuffer(buf, "<u2").reshape(rows, -1)[:, c0:c1]
            yield start, _calibrate(cropped, m)
            del buf, cropped


def _accumulate(path, m, line, col, result, weights):
    # 每个分段（及内部分块）只贡献属于自己的角点，最后一次归一化。
    row = line - m["first_line"]
    x = col - 1
    # 只在存在相邻分段时允许跨界一行，单文件图像的外圈不作外插。
    valid = (row > -1) & (row < m["lines"]) & (x >= 0) & (x <= m["columns"] - 1)
    if m["segment_num"] == 1:
        valid &= row >= 0
    if m["segment_num"] == m["total_segments"]:
        valid &= row <= m["lines"] - 1
    idx = np.flatnonzero(valid)
    if not idx.size:
        return
    y = row.ravel()[idx]
    x = x.ravel()[idx]
    r0, r1 = max(0, int(y.min()) - 2), min(m["lines"], int(y.max()) + 3)
    c0, c1 = max(0, int(x.min()) - 2), min(m["columns"], int(x.max()) + 3)
    x -= c0
    for start, tile in _tiles(path, m, r0, r1, c0, c1):
        sel = (y > start-1) & (y < start+len(tile))
        accumulate_tile(tile, idx[sel], y[sel] - start, x[sel], result, weights)


def accumulate_tile(tile, dest, ty, tx, result, weights):
    """累加当前切片内的双线性角点，跨片和缺测像元统一在最后归一化。"""
    row0 = np.floor(ty).astype(np.int32)
    col0 = np.floor(tx).astype(np.int32)
    dy, dx = (ty-row0).astype("f4"), (tx-col0).astype("f4")
    used = False
    for iy, wy in ((row0, 1-dy), (row0+1, dy)):
        for ix, wx in ((col0, 1-dx), (col0+1, dx)):
            ok = (iy >= 0) & (iy < len(tile)) & (ix >= 0) & (ix < tile.shape[1])
            data = tile[iy[ok], ix[ok]]
            w = (wy * wx)[ok]
            w[~np.isfinite(data)] = 0
            used = used or bool(w.any())
            data[w == 0] = 0
            pixels = dest[ok]
            result[pixels] += w * data
            weights[pixels] += w
    return used


def sample_band_bilinear(paths, lat, lon):
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    result = np.zeros(lat.size, np.float32)
    weights = np.zeros_like(result)
    previous = None
    for path in paths:
        m = read_hsd_header(path)
        geometry = tuple(m[k] for k in ("sub_lon", "CFAC", "LFAC", "COFF", "LOFF", "rs", "req", "rpol"))
        if geometry != previous:
            line, col = hsd.project(lat, lon, m)
            previous = geometry
        _accumulate(path, m, line, col, result, weights)
    result[weights == 0] = np.nan
    np.divide(result, weights, out=result, where=weights > 0)
    return result.reshape(lat.shape)


def _validate_hsd(part):
    m = read_hsd_header(part)
    expected = m["header_size"] + m["lines"] * m["columns"] * 2
    total = 0
    with _stream(part) as stream:
        while chunk := stream.read(CHUNK):
            total += len(chunk)
    if total != expected:
        raise ValueError(f"解压长度不符 {total}/{expected}")


def _validated(part, dest, validator):
    try:
        if validator(part) is False:
            raise ValueError("校验未通过")
    except (OSError, ValueError, EOFError, KeyError, TypeError, RuntimeError) as exc:
        part.unlink(missing_ok=True)
        raise OSError(f"下载文件完整性校验失败：{dest.name}，{exc}") from exc
    os.replace(part, dest)
    return dest


def _download_many(tasks, max_workers=4, *, segment_bands=None):
    """按 (目标路径, 无参下载函数) 的输入顺序返回结果。缺失分段以 None 标记整盘回退。"""
    results = [None] * len(tasks)
    pending = []
    for i, (dest, fetch) in enumerate(tasks):
        if dest.is_file():
            results[i] = fetch()
        else:
            pending.append(i)

    def run(i):
        try:
            return tasks[i][1]()
        except HTTPError as exc:
            if segment_bands is None or exc.code not in (403, 404):
                raise
            return None

    if len(pending) <= 1:
        for i in pending:
            results[i] = run(i)
        return results

    progress = DownloadProgress(len(pending))
    futures = {}

    def cancel(band=None):
        # 提交期间持同一把锁，确保失败线程在领取下个任务前能取消所有排队项。
        with progress.lock:
            for future, i in futures.items():
                if band is None or segment_bands[i] == band:
                    future.cancel()

    def worker(i):
        _worker.progress = progress
        try:
            path = run(i)
            if path is None and segment_bands is not None:
                cancel(segment_bands[i])
            else:
                progress.update(completed=True)
            return path
        except BaseException:
            cancel()
            raise
        finally:
            del _worker.progress

    try:
        with ThreadPoolExecutor(max_workers=min(4, max_workers, len(pending))) as pool:
            try:
                with progress.lock:
                    for i in pending:
                        futures[pool.submit(worker, i)] = i
                for future in as_completed(futures):
                    if not future.cancelled():
                        results[futures[future]] = future.result()
            except BaseException:
                cancel()
                raise
    finally:
        progress.update(final=True)
    return results


def download(url, dest, validator=None):
    """续传单个文件。仅在完整响应到达后验证并发布，不把错误页写进缓存。"""
    dest = Path(dest)
    if dest.is_file():
        if (validator or read_hsd_header)(dest) is False:
            raise OSError(f"缓存校验失败：{dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    reset = False
    warned = False
    last = time.monotonic()
    progress = getattr(_worker, "progress", None)
    tty = progress is None and sys.stderr.isatty()
    for attempt in range(5):
        start = part.stat().st_size if part.exists() else 0
        request = Request(url, headers={"Range": f"bytes={start}-"} if start else {})
        try:
            with urlopen(request, timeout=60) as response:
                code = response.status
                length = response.headers.get("Content-Length")
                length = int(length) if length is not None else None
                if code == 206:
                    cr = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr)
                    if match:
                        lo, hi, total = map(int, match.groups())
                    if (not match or lo != start or hi < lo or hi >= total
                            or (length is not None and length != hi-lo+1)):
                        raise HTTPError(url, 416, "Content-Range 无效", {}, None)
                elif code == 200:
                    if length is None or length <= 0:
                        raise OSError(f"缺少有效的 Content-Length：{dest.name}")
                    start, total = 0, length
                else:
                    raise HTTPError(url, code, "下载响应异常", {}, None)
                if not warned and total > 150 * 1024**2:
                    message = f"正在下载大文件 {dest.name}，总大小 {total/1024**2:.1f} MB"
                    if progress is None:
                        print(message, file=sys.stderr, flush=True)
                    else:
                        progress.message(message)
                    warned = True
                done, begin = start, time.monotonic()
                with part.open("ab" if start else "wb") as output:
                    while chunk := response.read(CHUNK):
                        output.write(chunk)
                        done += len(chunk)
                        if progress is not None:
                            progress.update(len(chunk))
                        elif tty and (now := time.monotonic()) - last >= 0.25:
                            percent = f"{done/total:.1%}" if total else "--%"
                            speed = (done-start) / 1024 / max(now-begin, 0.001)
                            print(f"\r{dest.name}  {done/1048576:.1f} MB  {percent}  {speed:.0f} KB/s",
                                  file=sys.stderr, flush=True, end="")
                            last = now
                if code == 206 and done > hi+1:
                    raise HTTPError(url, 416, "响应超过续传范围", {}, None)
                if total is not None and done != total:
                    raise OSError(f"下载长度不符 {done}/{total}")
        except (OSError, HTTPException, ValueError) as exc:
            if isinstance(exc, HTTPError):
                exc.close()
                if exc.code in (403, 404):
                    raise
                if exc.code == 416:
                    if reset:
                        raise OSError("服务器返回无效续传范围") from exc
                    reset = True
                    part.unlink(missing_ok=True)
                    continue
            if attempt == 4:
                raise OSError(f"下载失败：{dest.name}，{exc}") from exc
            time.sleep(0.5 * 2**attempt)
        else:
            if tty and last >= begin:
                print(file=sys.stderr)
            return _validated(part, dest, validator or _validate_hsd)
    raise OSError(f"续传重置后没有剩余尝试次数：{dest.name}")


def satellite(utc):
    if utc < START:
        raise ValueError("向日葵 8/9 归档始于 2015-07-07 00:00 UTC")
    return "H09" if utc >= SWITCH else "H08"


def slot(utc):
    return utc.replace(minute=utc.minute//10*10, second=0, microsecond=0)


def _base(utc):
    return f"https://noaa-himawari{satellite(utc)[-1]}.s3.amazonaws.com/"


def _prefix(utc, mode):
    return f"AHI-L1b-{mode}/{slot(utc):%Y/%m/%d/%H%M}/"


def _ahi_resolution(band):
    return 5 if band == 3 else 10 if band <= 4 else 20


def filename(utc, band, area, segment=None):
    resolution = f"{_ahi_resolution(band):02d}"
    suffix = "0101" if segment is None else f"{segment:02d}10"
    return (f"HS_{satellite(utc)}_{slot(utc):%Y%m%d_%H%M}_B{band:02d}_"
            f"{area}_R{resolution}_S{suffix}.DAT.bz2")


def list_slot(utc, mode):
    query = urlencode({"list-type": "2", "prefix": _prefix(utc, mode)}, safe="/")
    try:
        with urlopen(_base(utc) + "?" + query, timeout=20) as response:
            root = ElementTree.parse(response)
    except HTTPError as exc:
        if exc.code in (403, 404):
            return set()
        raise
    return {node.text.rsplit("/", 1)[-1] for node in root.findall(".//{*}Key") if node.text}


def boundary(center, width_km):
    coords = np.linspace(-width_km/2, width_km/2, 65)
    edge = np.full_like(coords, width_km/2)
    return hsd.xy_to_latlon(np.r_[coords, coords, edge, -edge],
                            np.r_[edge, -edge, coords, coords], *center)


def target_covers(m, center, width_km):
    line, col = hsd.project(*boundary(center, width_km), m)
    row = line - m["first_line"] + 1
    return bool(np.all((row >= 1) & (row <= m["lines"]) & (col >= 1) & (col <= m["columns"])))


def required_segments(lat, lon):
    line, _ = hsd.project(lat, lon)
    if not np.isfinite(line).any():
        raise ValueError("窗口在向日葵可视圆盘外")
    lo = max(1, math.floor(np.nanmin(line)))
    hi = min(5500, math.ceil(np.nanmax(line)))
    return list(range((lo-1)//550+1, (hi-1)//550+2))


@dataclass
class Scene:
    utc: datetime
    mode: str
    satellite: str
    files: dict[int | str, list[Path]] = field(default_factory=dict)
    resolution_km: dict[int | str, float] = field(default_factory=dict)
    band_modes: dict[int | str, str] = field(default_factory=dict)
    sub_lon: float = 140.7

    def resolution(self, band):
        if band in self.resolution_km:
            return self.resolution_km[band]
        if isinstance(band, int):
            # 本地 HSD 优先使用文件标明的 Rxx，改名文件按 AHI 通道回退。
            match = re.search(r"_R(\d\d)_S", self.files[band][0].name, re.I)
            return (int(match[1]) if match else _ahi_resolution(band)) / 10
        raise ValueError(f"缺少 {band} 的分辨率信息")


class MissingScan(OSError):
    """归档缺帧，区别于下载或文件校验错误。"""


def _fetch(utc, mode, name, cache):
    return download(_base(utc) + _prefix(utc, mode) + name, Path(cache) / name)


def _max_width(width):
    return max(width.values(), default=0) if isinstance(width, dict) else width


def _band_segments(center, bands, width):
    """按波段实际画幅计算所需 FLDK 分段，相同画幅复用一次投影。"""
    cache = {}
    result = {}
    for band in bands:
        w = width[band] if isinstance(width, dict) else width
        if w not in cache:
            cache[w] = required_segments(*boundary(center, w))
        result[band] = cache[w]
    return result


def fetch_fldk(utc, bands, segments, cache=CACHE):
    scene = Scene(utc, "FLDK", satellite(utc))
    root = Path(cache)
    requests = {}
    pending = {}
    paths = {}
    for band in sorted(set(bands)):
        full = filename(utc, band, "FLDK")
        if (root / full).is_file():
            scene.files[band] = [_fetch(utc, "FLDK", full, cache)]
            continue
        segs = segments[band] if isinstance(segments, dict) else segments
        requests[band] = [(band, seg) for seg in segs]
        for key in requests[band]:
            name = filename(utc, band, "FLDK", key[1])
            if (root / name).is_file():
                paths[key] = _fetch(utc, "FLDK", name, cache)
            else:
                pending[key] = name

    # 任一波段的落盘分段即可证明该槽使用十段格式。
    pattern = f"HS_{scene.satellite}_{slot(utc):%Y%m%d_%H%M}_B*_FLDK_R*_S*10.DAT.bz2"
    if pending and not paths and not any(p.is_file() for p in root.glob(pattern)):
        probe = min(pending, key=lambda k: (k[0] <= 6, *k))
        try:
            paths[probe] = _fetch(utc, "FLDK", pending.pop(probe), cache)
        except HTTPError as exc:
            if exc.code not in (403, 404):
                raise
            pending.clear()

    def task(name):
        return root / name, partial(_fetch, utc, "FLDK", name, cache)

    parts = _download_many([task(name) for name in pending.values()],
                           segment_bands=[band for band, seg in pending])
    paths.update(zip(pending, parts))
    fallback = []
    for band, keys in requests.items():
        if keys and all(paths.get(key) is not None for key in keys):
            scene.files[band] = [paths[key] for key in keys]
        else:
            fallback.append(band)
    fulls = _download_many([task(filename(utc, b, "FLDK")) for b in fallback])
    for band, path in zip(fallback, fulls):
        scene.files[band] = [path]
    scene.files = dict(sorted(scene.files.items()))
    return scene


def _target_area(utc):
    return f"R30{1 + int((utc-slot(utc)).total_seconds())//150}"


def _fldk_slots(utc):
    return sorted((slot(utc) + timedelta(minutes=i) for i in (0, 10, -10)),
                  key=lambda t: abs(t-utc))


def is_slot_cached(utc, bands, cache=CACHE, *, target=True, center=None, width=None):
    """离线估算缓存命中。指定窗口时核对机动域覆盖和最近全圆盘的所需分段。"""
    bands = set(bands)
    if not bands:
        return True
    cache = Path(cache)
    if not cache.is_dir():
        return False
    if target and (utc - slot(utc)).total_seconds() % 150 == 0:
        paths = [cache / filename(utc, b, _target_area(utc)) for b in bands]
        if all(p.is_file() for p in paths):
            if center is None or width is None:
                return True
            try:
                if target_covers(read_hsd_header(paths[0]), center, _max_width(width)):
                    return True
            except (OSError, EOFError, ValueError):
                pass
    t = _fldk_slots(utc)[0]
    seg_map = None
    for band in bands:
        if (cache / filename(t, band, "FLDK")).is_file():
            continue
        if center is None or width is None:
            if not any((cache / filename(t, band, "FLDK", s)).is_file() for s in range(1, 11)):
                return False
        else:
            if seg_map is None:
                seg_map = _band_segments(center, bands, width)
            if not all((cache / filename(t, band, "FLDK", s)).is_file() for s in seg_map[band]):
                return False
    return True


def _target(utc, keys, center, bands, width, cache):
    area = _target_area(utc)
    # 先用较小的红外文件检查窗口能否完整落在机动域内。
    names = {b: filename(utc, b, area) for b in sorted(set(bands), key=lambda b: (b <= 6, b))}
    if not keys.issuperset(names.values()):
        return None
    scene = Scene(utc, "Target", satellite(utc))
    if not names:
        return scene
    first = next(iter(names))
    try:
        path = _fetch(utc, "Target", names.pop(first), cache)
        if not target_covers(read_hsd_header(path), center, _max_width(width)):
            return None
        scene.files[first] = [path]
        paths = _download_many([(Path(cache) / name, partial(_fetch, utc, "Target", name, cache))
                                for name in names.values()])
    except HTTPError as exc:
        if exc.code in (403, 404):
            return None
        raise
    for band, path in zip(names, paths):
        scene.files[band] = [path]
    return scene


def fetch_scene(utc, plan, cache=CACHE, *, target=True, latest=False):
    """plan(实际时刻) 返回图心、波段并集、最大画幅或按波段画幅字典。回退后重新定位并判断昼夜。"""
    satellite(utc)
    aligned = (utc - slot(utc)).total_seconds() % 150 == 0
    if latest:
        slots = [slot(utc) - timedelta(minutes=10*i) for i in range(18)]
    else:
        slots = _fldk_slots(utc)
    if target and aligned and not latest:
        center, bands, width = plan(utc)
        if not bands:
            return Scene(utc, "Target", satellite(utc))
        scene = _target(utc, list_slot(utc, "Target"), center, bands, width, cache)
        if scene:
            return scene
    for t in slots:
        if t < START:
            continue
        if latest and target:
            keys = list_slot(t, "Target")
            for i in reversed(range(4)):
                scan = t + timedelta(seconds=150*i)
                if scan > utc or not any(f"_R30{i+1}_" in key for key in keys):
                    continue
                center, bands, width = plan(scan)
                if not bands:
                    return Scene(scan, "Target", satellite(scan))
                scene = _target(scan, keys, center, bands, width, cache)
                if scene:
                    return scene
        available = list_slot(t, "FLDK") if latest else None
        if latest and not available:
            continue
        center, bands, width = plan(t)
        if not bands:
            return Scene(t, "FLDK", satellite(t))
        seg_map = _band_segments(center, bands, width)
        if latest and any(filename(t, b, "FLDK") not in available and
                          any(filename(t, b, "FLDK", s) not in available for s in seg_map[b])
                          for b in bands):
            continue
        unique = {tuple(s) for s in seg_map.values()}
        segments = next(iter(seg_map.values())) if len(unique) == 1 else seg_map
        try:
            return fetch_fldk(t, bands, segments, cache)
        except HTTPError as exc:
            if exc.code not in (403, 404):
                raise
    raise MissingScan("附近时次没有可用的向日葵扫描")


_NAME = re.compile(r"HS_(H0[89])_(\d{8}_\d{4})_B(\d\d)_(FLDK|R30[1-4])_R\d\d_S(\d\d)\d\d\.DAT(?:\.bz2)?$", re.I)


def _identify(path):
    match = _NAME.fullmatch(path.name)
    if match:
        sat, tag, band, area, seg = match.groups()
        base = datetime.strptime(tag, "%Y%m%d_%H%M").replace(tzinfo=UTC)
        sat, area = sat.upper(), area.upper()
    else:
        m = read_hsd_header(path)
        name = m.get("satellite", "").upper()
        found = re.fullmatch(r"(?:HIMAWARI[- ]?|H)0?([89])", name)
        area = m.get("area", "")
        if area == "R3":
            area += m.get("sub_area", "").zfill(2)
        if not found or not re.fullmatch("FLDK|R30[1-4]", area):
            raise ValueError(f"无法识别向日葵 8/9 扫描：{path.name}")
        sat = "H0" + found[1]
        base = slot(datetime(1858, 11, 17, tzinfo=UTC) + timedelta(days=m["start_mjd"], seconds=1))
        band, seg = m["band_num"], m["segment_num"]
    mode = "FLDK" if area == "FLDK" else "Target"
    utc = base if mode == "FLDK" else base + timedelta(seconds=150*(int(area[-1])-1))
    if utc < START or not 1 <= int(band) <= 16:
        raise ValueError(f"时刻或波段不符：{path.name}")
    return utc, mode, sat, int(band), int(seg)


def _local_files(path):
    if not path.is_dir():
        yield path
        return
    for child in sorted(path.iterdir()):
        if child.is_dir() and not child.is_symlink():
            yield from sorted(child.iterdir())
        else:
            yield child


def local_scenes(paths, *, target=True):
    groups = {}
    h5_files = []
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for item in paths:
        path = Path(item).expanduser()
        if not path.exists():
            raise ValueError(f"本地路径不存在：{item}")
        for file in _local_files(path):
            if file.is_file() and file.name.lower().endswith((".dat", ".dat.bz2")):
                utc, mode, sat, band, seg = _identify(file)
                if not target and mode == "Target":
                    continue
                groups.setdefault((utc, mode, sat), {}).setdefault(band, {})[seg] = file
            elif file.is_file() and file.suffix.lower() in (".nc", ".hdf"):
                h5_files.append(file)
    scenes = [Scene(*key, {b: [parts[s] for s in sorted(parts)] for b, parts in bands.items()})
              for key, bands in groups.items()]
    if h5_files:
        if __package__:
            from . import cloud_h5
        else:
            import cloud_h5
        scenes.extend(cloud_h5.local_scenes(h5_files, target=target))
    if not scenes:
        raise ValueError("未找到本地 .DAT、.DAT.bz2、.nc 或 .HDF 文件")
    return sorted(scenes, key=lambda s: (s.utc, s.satellite, s.mode))
