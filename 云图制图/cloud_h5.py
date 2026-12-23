"""GK-2A AMI 与 FY-4 AGRI 的 HDF5 窗口读取、同帧归组和 AMI 公开归档。"""
from datetime import UTC, datetime, timedelta
from functools import partial
import math
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import urlencode
from xml.etree import ElementTree

import h5py
import numpy as np

if __package__:
    from . import cloud_inputs as ci, cloud_specs as specs
else:
    import cloud_inputs as ci
    import cloud_specs as specs

START = datetime(2023, 2, 1, tzinfo=UTC)
BASE = "https://noaa-gk2a-pds.s3.amazonaws.com/"
WAVELENGTH = dict(SW038=3.83, WV063=6.21, WV069=6.94, WV073=7.33, IR105=10.35, IR123=12.36)
FY_GRID = {500: (10991.5, 81865099.), 1000: (5495.5, 40932549.),
           2000: (2747.5, 20466274.), 4000: (1373.5, 10233137.)}
GK_LA_NOMINAL = dict(sub_lon=128.2, rs=42164.0, req=6378.137, rpol=6356.7523,
                     CFAC=20425338.9, LFAC=20425338.9, COFF=314.3, LOFF=2089.6,
                     first_line=1, lines=500, columns=500)
GK_NAME = re.compile(r"gk2a_ami_le1b_(\w{5})_(la|fd)(\d{3})ge_(\d{12})\.nc", re.I)
FY_NAME = re.compile(r"(FY4[AB])-_AGRI--_N_(DISK|REGC)_.*?_(\d{14})_\d{14}_"
                     r"(0500|1000|2000|4000)M_.*\.HDF", re.I)


def _value(attrs, key, default=None):
    if key not in attrs:
        if default is None:
            raise ValueError(f"缺少属性 {key}")
        return default
    item = np.asarray(attrs[key]).reshape(-1)
    if not item.size:
        raise ValueError(f"空属性 {key}")
    value = item.item(0)
    return value.decode().strip(" \0") if isinstance(value, bytes) else value


def _number(attrs, key, default=None):
    value = float(_value(attrs, key, default))
    if not math.isfinite(value):
        raise ValueError(f"无效属性 {key}")
    return value


def on_disk(center, sub_lon):
    geometry = dict(ci.hsd.NOMINAL, sub_lon=sub_lon)
    return bool(np.isfinite(ci.hsd.project(*center, geometry)[0]))


def la_might_cover(center, width_km=0):
    """基于 GK-2A 固定 LA 域 (500×500 @ 2km) 做前置几何粗筛，避免盲拉探测文件。"""
    line, col = ci.hsd.project(*ci.boundary(center, width_km), GK_LA_NOMINAL)
    return bool(np.all((line >= -80) & (line <= 581) & (col >= -80) & (col <= 581)))


def gk_projection(a):
    m = dict(sub_lon=math.degrees(_number(a, "sub_longitude")),
             rs=_number(a, "nominal_satellite_height") / 1000,
             req=_number(a, "earth_equatorial_radius") / 1000,
             rpol=_number(a, "earth_polar_radius") / 1000,
             CFAC=_number(a, "cfac"), LFAC=-_number(a, "lfac"),
             COFF=_number(a, "coff"), LOFF=_number(a, "loff"), first_line=1)
    if min(m["CFAC"], m["LFAC"], m["rpol"], m["req"]) <= 0 or m["rs"] <= m["req"]:
        raise ValueError("GK-2A 投影参数无效")
    return m


def _gk_metadata(f, channel):
    ds = f.get("image_pixel_values")
    if (not isinstance(ds, h5py.Dataset) or ds.ndim != 2 or not min(ds.shape)
            or ds.dtype.kind != "u" or ds.dtype.itemsize != 2):
        raise ValueError("缺少二维 uint16 image_pixel_values")
    a = f.attrs
    m = gk_projection(a)
    m.update(lines=ds.shape[0], columns=ds.shape[1])
    actual = str(_value(ds.attrs, "channel_name", channel)).upper()
    if channel and actual != channel:
        raise ValueError(f"AMI 通道不符 {actual}/{channel}")
    bits = int(_number(ds.attrs, "number_of_valid_bits_per_pixel"))
    dqf = int(_number(ds.attrs, "number_of_data_quality_flag_bits_per_pixel", 2))
    total = int(_number(ds.attrs, "number_of_total_bits_per_pixel", 16))
    if not (0 < bits <= total-dqf < total <= 16):
        raise ValueError("AMI 像元位数无效")
    cal = dict(mask=(1 << bits)-1, shift=total-dqf, gain=_number(a, "DN_to_Radiance_Gain"),
               offset=_number(a, "DN_to_Radiance_Offset"))
    if actual == "VI006" or (actual not in WAVELENGTH and "Radiance_to_Albedo_c" in a):
        cal["albedo"] = _number(a, "Radiance_to_Albedo_c")
    else:
        wave = WAVELENGTH.get(actual) or _number(a, "channel_center_wavelength")
        h, k, c = (_number(a, key) for key in ("Plank_constant_h", "Boltzmann_constant_k", "light_speed"))
        if min(wave, h, k, c) <= 0:
            raise ValueError("AMI 红外常数无效")
        nu = 1 / (wave * 1e-6)
        cal.update(planck=2*h*c*c*nu**3, temp=h*c*nu/k,
                   coeff=tuple(_number(a, f"Teff_to_Tbb_c{i}") for i in range(3)))
    return ds, m, cal


def validate_gk(path):
    match = GK_NAME.fullmatch(Path(path).name.removesuffix(".part"))
    with h5py.File(path, "r") as f:
        _, m, _ = _gk_metadata(f, match[1].upper() if match else "")
        return m


def _gk_calibrate(raw, cal):
    bad = (raw >> cal["shift"]) >= 2
    rad = (raw & cal["mask"]).astype("f4")
    rad *= cal["gain"]
    rad += cal["offset"]
    if "albedo" in cal:
        rad[bad | (rad < 0)] = np.nan
        rad *= cal["albedo"]
        return rad
    rad[bad | (rad <= 0)] = np.nan
    rad *= 1e-5  # mW/(m² sr cm⁻¹) -> W/(m² sr m⁻¹)
    np.divide(cal["planck"], rad, out=rad)
    np.log1p(rad, out=rad)
    np.divide(cal["temp"], rad, out=rad)
    a, b, c = cal["coeff"]
    return (a-273.15) + rad*(b+c*rad)


def fy_projection(a, meters):
    off, fac = FY_GRID[meters]
    req = (_number(a, "Semimajor axis of ellipsoid") if "Semimajor axis of ellipsoid" in a
           else _number(a, "dEA", 6378.137))
    if req > 10000:
        req /= 1000
    if "Semiminor axis of ellipsoid" in a:
        rpol = _number(a, "Semiminor axis of ellipsoid")
        if rpol > 10000:
            rpol /= 1000
    elif "dObRecFlat" in a:
        inv = _number(a, "dObRecFlat")
        if inv <= 1:
            raise ValueError("无效的椭球扁率倒数")
        rpol = req*(1-1/inv)
    else:
        rpol = 6356.7523
    height = _number(a, "NOMSatHeight", 42164.)
    if height > 42e6:
        height /= 1000
    elif height > 30e6:
        height = height/1000 + req
    elif height <= 40000:
        height += req
    if min(req, rpol) <= 0 or height <= req:
        raise ValueError("FY-4 投影参数无效")
    return dict(sub_lon=_number(a, "NOMCenterLon"), req=req, rpol=rpol, rs=height,
                COFF=off, LOFF=off, CFAC=fac, LFAC=fac,
                first_line=_number(a, "Begin Line Number", 0),
                first_pixel=_number(a, "Begin Pixel Number", 0))


def _fy_dataset(f, group, name):
    ds = f.get(f"{group}/{name}")
    if ds is None:
        ds = f.get(name)
    if not isinstance(ds, h5py.Dataset):
        raise ValueError(f"缺少 AGRI 数据集 {name}")
    return ds


def _valid(raw, attrs):
    ok = (raw >= 0) & (raw < 65534)
    for key in ("FillValue", "_FillValue"):
        if key in attrs:
            ok &= raw != _value(attrs, key)
    if "valid_range" in attrs:
        low, high = np.asarray(attrs["valid_range"]).ravel()
        ok &= (raw >= low) & (raw <= high)
    return ok


def _fy_calibrate(f, ds, channel, raw):
    ok = _valid(raw, ds.attrs)
    if channel == "C02":
        coef = _fy_dataset(f, "Calibration", "CALIBRATION_COEF(SCALE+OFFSET)")
        if coef.ndim != 2 or coef.shape[1] != 2 or not coef.shape[0]:
            raise ValueError("AGRI 反射率定标表形状无效")
        scale, offset = coef[0 if len(coef) == 1 else int(channel[1:])-1, 0:2]
        data = raw.astype("f4")
        data[~ok] = np.nan
        data *= scale
        data += offset
        data[(data < 0) | ~np.isfinite(data)] = np.nan
        return data
    lut = _fy_dataset(f, "Calibration", "CALChannel"+channel[1:])
    if lut.ndim != 1:
        raise ValueError("AGRI 亮温定标表应为一维")
    ok &= raw < len(lut)
    data = np.full(raw.shape, np.nan, "f4")
    if ok.any():
        dn = raw[ok].astype(np.int32)
        lo, hi = int(dn.min()), int(dn.max())+1
        table = lut[lo:hi].astype("f4")
        table[(table <= 0) | ~np.isfinite(table) | ~_valid(table, lut.attrs)] = np.nan
        data[ok] = table[dn-lo] - 273.15
    return data


def _window(row, col, shape):
    height, width = shape
    # 实测角点往返投影有约 1e-11 像元的舍入误差。
    eps = 1e-9
    valid = (row >= -eps) & (row <= height-1+eps) & (col >= -eps) & (col <= width-1+eps)
    idx = np.flatnonzero(valid)
    if not idx.size:
        return
    y, x = row.ravel()[idx].clip(0, height-1), col.ravel()[idx].clip(0, width-1)
    r0, r1 = max(0, int(y.min())-2), min(height, math.ceil(y.max())+3)
    c0, c1 = max(0, int(x.min())-2), min(width, math.ceil(x.max())+3)
    # 限制临时定标数组大小。画幅包住整个局部域时也分片读取。
    step = min(1024, max(1, height//2)) if (r1-r0, c1-c0) == shape else 1024
    for start in range(r0, r1, step):
        stop = min(start+step, r1)
        keep = (y > start-1) & (y < stop)
        if keep.any():
            yield start, stop, c0, c1, idx[keep], y[keep]-start, x[keep]-c0


def sample_band(scene, channel, lat, lon, *, info=None):
    """仅定标投影包围盒。返回重采样数组及实际用于标签的主通道。"""
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    data = np.full(lat.size, np.nan, "f4")
    gk = scene.satellite == "GK2A"
    backup = channel == "C08" and "C07" in scene.files
    c07_files = set(scene.files.get("C07", ()))
    primary_used = False
    flat_lat, flat_lon = lat.ravel(), lon.ravel()
    pending = np.arange(lat.size, dtype=np.intp)
    same_file_hit = np.zeros(lat.size, dtype=bool)
    used_modes, used_res = [], []
    for path in scene.files[channel]:
        if not pending.size:
            break
        same_file = backup and path in c07_files
        sub_res = np.zeros(pending.size, "f4")
        sub_w = np.zeros_like(sub_res)
        with h5py.File(path, "r") as f:
            if gk:
                ds, m, cal = _gk_metadata(f, channel)
                mode = scene.band_modes.get(channel, scene.mode)
                km = scene.resolution_km.get(channel)
            else:
                _, _, mode, meters = _fy_identity(path, f)
                km = meters / 1000
                ds = _fy_dataset(f, "Data", "NOMChannel"+channel[1:])
                m = fy_projection(f.attrs, meters)
            line, col = ci.hsd.project(flat_lat[pending], flat_lon[pending], m)
            row, x = line-m["first_line"], col-m.get("first_pixel", 1)
            height, width = ds.shape
            eps = 1e-9
            covered = (row >= -eps) & (row <= height-1+eps) & (x >= -eps) & (x <= width-1+eps)
            if not covered.any():
                continue
            if mode and mode not in used_modes:
                used_modes.append(mode)
            if km is not None:
                used_res.append(km)
            for r0, r1, c0, c1, dest, ty, tx in _window(row, x, ds.shape):
                raw = ds[r0:r1, c0:c1]
                tile = _gk_calibrate(raw, cal) if gk else _fy_calibrate(f, ds, channel, raw)
                primary_used |= ci.accumulate_tile(tile, dest, ty, tx, sub_res, sub_w)
                # 同一网格先按角点补缺，两个通道的权重最后一起归一化。
                if same_file and not np.isfinite(tile).all():
                    other = _fy_dataset(f, "Data", "NOMChannel07")
                    alt = _fy_calibrate(f, other, "C07", other[r0:r1, c0:c1])
                    alt[np.isfinite(tile)] = np.nan
                    ci.accumulate_tile(alt, dest, ty, tx, sub_res, sub_w)
        # 仅几何上落在该高分文件行列域外的点继续回退；域内坏像元保持 NaN。
        hit = pending[covered]
        sub_res[sub_w == 0] = np.nan
        np.divide(sub_res, sub_w, out=sub_res, where=sub_w > 0)
        data[hit] = sub_res[covered]
        if same_file:
            same_file_hit[hit] = True
        pending = pending[~covered]
    if backup:
        bad = ~np.isfinite(data) & ~same_file_hit
        if bad.any():
            c07_meta = {} if info is not None else None
            data[bad] = sample_band(scene, "C07", flat_lat[bad], flat_lon[bad], info=c07_meta)[0]
            if not primary_used and c07_meta:
                used_modes = [part for part in c07_meta.get("mode", "").split("/") if part]
                km = c07_meta.get("resolution_km")
                used_res = [km] if km is not None else []
    if info is not None:
        if used_modes:
            info["mode"] = "/".join(used_modes)
        if used_res:
            info["resolution_km"] = min(used_res)
    return data.reshape(lat.shape), "C07" if backup and not primary_used else channel


def _fy_identity(path, f):
    a = f.attrs
    match = FY_NAME.fullmatch(path.name)
    if match:
        sat, mode, stamp, meters = match.groups()
        utc = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        return utc, sat.upper(), mode.upper(), int(meters)
    sat = re.sub(r"[- ]", "", str(_value(a, "Satellite Name")).upper())
    if sat not in ("FY4A", "FY4B"):
        raise ValueError(f"无法识别 AGRI 卫星 {path.name}")
    date = _value(a, "Observing Beginning Date")
    time = _value(a, "Observing Beginning Time")
    utc = specs.parse_utc(f"{date}T{time}").replace(microsecond=0)
    offset = _number(a, "Begin Line Number", 0) or _number(a, "Begin Pixel Number", 0)
    mode = "REGC" if offset else "DISK"
    for key in ("Observation Mode", "Region Name", "Data Level"):
        tag = re.search("DISK|REGC", str(_value(a, key, "")), re.I)
        if tag:
            mode = tag[0].upper()
            break
    for key in ("Resolution", "Spatial Resolution", "NOMResolution", "Data Level"):
        text = str(_value(a, key, "")).upper()
        if key == "Data Level" and "M" not in text:
            continue
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:KM|M|$)", text)
        if match:
            value = float(match[1])
            meters = int(value*1000 if value <= 4 else value)
            if meters in FY_GRID:
                return utc, sat, mode, meters
    columns = _number(a, "Number Of Columns", 0)
    if not columns and mode == "DISK":
        data = f.get("Data", f)
        columns = next((data[name].shape[1] for name in data
                        if re.fullmatch(r"NOMChannel\d\d", name) and data[name].ndim == 2), 0)
    for meters, (off, _) in FY_GRID.items():
        if columns == 2*off+1:
            return utc, sat, mode, meters
    raise ValueError(f"缺少可识别的 AGRI 分辨率 {path.name}")


def _add_band(scene, channel, path, km, mode):
    if km < scene.resolution_km.get(channel, math.inf):
        scene.files[channel] = [path]
        scene.resolution_km[channel] = km
        scene.band_modes[channel] = mode


def local_scenes(paths, *, target=True):
    groups = {}
    fy_candidates = {}
    for path in sorted(map(Path, paths)):
        with h5py.File(path, "r") as f:
            if path.suffix.lower() == ".nc":
                match = GK_NAME.fullmatch(path.name) or GK_NAME.fullmatch(str(_value(f.attrs, "file_name", "")))
                if not match:
                    raise ValueError(f"无法识别 AMI 文件 {path.name}")
                channel, mode, res, stamp = match.groups()
                channel, mode = channel.upper(), mode.upper()
                if not target and mode == "LA":
                    continue
                utc = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=UTC)
                _, m, _ = _gk_metadata(f, channel)
                scene = groups.setdefault((utc, "GK2A", mode), ci.Scene(utc, mode, "GK2A", sub_lon=m["sub_lon"]))
                _add_band(scene, channel, path, int(res)/10, mode)
                continue
            utc, sat, mode, meters = _fy_identity(path, f)
            if not target and mode == "REGC":
                continue
            sub_lon = _number(f.attrs, "NOMCenterLon")
            key = (utc, sat)
            scene = groups.setdefault(key, ci.Scene(utc, mode, sat, sub_lon=sub_lon))
            bands = fy_candidates.setdefault(key, {})
            seen_ch = set()
            for group in (f, f.get("Data", {})):
                for name in group:
                    if re.fullmatch(r"NOMChannel\d\d", name) and group[name].ndim == 2:
                        ch = "C"+name[-2:]
                        if ch in seen_ch:
                            continue
                        seen_ch.add(ch)
                        bands.setdefault(ch, []).append((meters/1000, mode != "REGC", str(path), path, mode))
    for key, bands in fy_candidates.items():
        scene = groups[key]
        for ch, items in bands.items():
            items.sort(key=lambda item: (item[0], item[1], item[2]))
            scene.files[ch] = [item[3] for item in items]
            scene.resolution_km[ch] = items[0][0]
            scene.band_modes[ch] = items[0][4]
        scene.mode = "/".join(sorted(set(scene.band_modes.values())))
    return [s for s in groups.values() if s.files]


def filename(utc, channel, mode):
    res = "005" if channel.upper() == "VI006" else "020"
    return f"gk2a_ami_le1b_{channel.lower()}_{mode.lower()}{res}ge_{utc:%Y%m%d%H%M}.nc"


def _prefix(utc, mode):
    return f"AMI/L1B/{mode}/{utc:%Y%m/%d/%H}/"


def list_hour(utc, mode):
    params = {"list-type": "2", "prefix": _prefix(utc, mode)}
    keys, tokens = set(), set()
    while True:
        try:
            with ci.urlopen(BASE + "?" + urlencode(params, safe="/"), timeout=20) as response:
                root = ElementTree.parse(response)
        except HTTPError as exc:
            if exc.code in (403, 404) and not tokens:
                return set()
            raise
        keys.update(node.text.rsplit("/", 1)[-1] for node in root.findall(".//{*}Key") if node.text)
        if root.findtext("{*}IsTruncated", "").strip().lower() != "true":
            return keys
        token = root.findtext("{*}NextContinuationToken")
        if not token or token in tokens:
            raise OSError("GK-2A 归档分页令牌缺失或重复")
        tokens.add(token)
        params["continuation-token"] = token


def _la_slot(utc):
    return utc.replace(minute=utc.minute//2*2, second=0, microsecond=0)


def _gk_candidates(utc, mode, latest):
    if mode == "LA":
        first = _la_slot(utc)
        slots = (first-timedelta(minutes=2*i) for i in range(90 if latest else 1))
    elif latest:
        slots = (ci.slot(utc)-timedelta(minutes=10*i) for i in range(18))
    else:
        slots = ci._fldk_slots(utc)
    listings = {}
    for t in slots:
        if t < START:
            continue
        prefix = _prefix(t, mode)
        if prefix not in listings:
            listings[prefix] = list_hour(t, mode)
        keys = listings[prefix]
        if any(key.endswith(f"_{t:%Y%m%d%H%M}.nc") for key in keys):
            yield t, keys


def _gk_order(channels, mode):
    order = sorted(channels, key=lambda c: (c == "VI006", c))
    if mode == "LA" and ("IR105" in channels or order == ["VI006"]):
        # 纯可见光请求也用小红外文件探测，覆盖后才下载 VI006。
        return ["IR105"] + [c for c in order if c != "IR105"]
    return order


def _prefer_ahi(center, bands):
    return 3 in bands or center[1] % 360 >= 134.45


def is_slot_cached(utc, bands, cache=ci.CACHE, *, sat="gk2a", target=True, center=None, width=0):
    """离线估计首选扫描是否齐全。无法预知归档缺帧，不把备选卫星的缓存算作命中。"""
    bands = set(bands)
    if not bands:
        return True
    cache = Path(cache)
    if not cache.is_dir():
        return False

    def ahi_cached():
        return ci.is_slot_cached(utc, bands, cache, target=target, center=center, width=width)

    if sat == "himawari":
        return ahi_cached()
    if utc < START or (center is not None and not on_disk(center, 128.2)):
        return sat == "auto" and ahi_cached()
    channels = set(specs.channels("GK2A", bands).values())
    if target and (center is None or la_might_cover(center, ci._max_width(width))):
        t = _la_slot(utc)
        paths = [cache / filename(t, c, "LA") for c in _gk_order(channels, "LA")]
        if paths and all(p.is_file() for p in paths):
            if center is None:
                return True
            try:
                if ci.target_covers(validate_gk(paths[0]), center, ci._max_width(width)):
                    return True
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                return False
    if sat == "auto" and center is not None and ci.hsd.on_disk(*center) and _prefer_ahi(center, bands):
        return ahi_cached()
    t = ci._fldk_slots(utc)[0]
    return bool(channels) and all((cache / filename(t, c, "FD")).is_file() for c in channels)


def _find_gk(utc, plan, cache, mode, latest):
    if mode == "LA":
        center, _, width = plan(utc)
        if not la_might_cover(center, ci._max_width(width)):
            return None
    for t, keys in _gk_candidates(utc, mode, latest):
        center, bands, width = plan(t)
        if not on_disk(center, 128.2):
            continue
        if mode == "LA" and not la_might_cover(center, ci._max_width(width)):
            return None
        scene = ci.Scene(t, mode, "GK2A", sub_lon=128.2)
        if not bands:
            return scene
        channels = set(specs.channels("GK2A", bands).values())
        order = _gk_order(channels, mode)
        names = [filename(t, c, mode) for c in order]
        if not all(name in keys for name in names):
            continue
        prefix = BASE + _prefix(t, mode)

        def fetch(name):
            return ci.download(prefix + name, Path(cache) / name, validator=validate_gk)

        paths = []
        try:
            if mode == "LA" and names:
                path = fetch(names.pop(0))
                # 最新完整帧不覆盖即回退，不用过时的 LA 取代更新的全圆盘。
                if not ci.target_covers(validate_gk(path), center, ci._max_width(width)):
                    return None
                paths.append(path)
            paths.extend(ci._download_many([(Path(cache) / name, partial(fetch, name)) for name in names]))
        except HTTPError as exc:
            if exc.code in (403, 404):
                continue
            raise
        for channel, path in zip(order, paths):
            if channel in channels:
                _add_band(scene, channel, path, .5 if channel == "VI006" else 2., mode)
        return scene
    return None


def fetch_scene(utc, plan, cache=ci.CACHE, *, sat="gk2a", target=True, latest=False):
    """按请求时刻和图心路由。每个实际扫描重新做路径定位、昼夜选择和画幅计算。"""
    def himawari():
        return ci.fetch_scene(utc, plan, cache, target=target, latest=latest)

    if sat == "himawari" or (sat == "auto" and utc < START):
        return himawari()
    if utc < START:
        raise ValueError("GK-2A 归档始于 2023-02-01 UTC")
    center, bands, _ = plan(utc)
    if not on_disk(center, 128.2):
        if sat == "auto":
            return himawari()
        raise ValueError("图心超出 GK-2A 可视圆盘")
    if not bands:
        return ci.Scene(utc, "LA" if target else "FD", "GK2A", sub_lon=128.2)
    if target:
        scene = _find_gk(utc, plan, cache, "LA", latest)
        if scene is not None:
            return scene
    both = sat == "auto" and ci.hsd.on_disk(*center)
    prefer_ahi = both and _prefer_ahi(center, bands)
    if prefer_ahi:
        try:
            return himawari()
        except ci.MissingScan:
            pass
    scene = _find_gk(utc, plan, cache, "FD", latest)
    if scene is not None:
        return scene
    if both and not prefer_ahi:
        return himawari()
    raise ci.MissingScan("附近时次没有可用的 GK-2A 扫描")
