"""Windowed geographic sampling of packed gridded infrared brightness temperatures."""
import bz2
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import gzip
from io import BytesIO
from pathlib import Path
import re

import numpy as np


EXTENSIONS = (".nc", ".nc4", ".cdf", ".nc.gz", ".nc.bz2", ".h5", ".hdf5", ".npz")
CHANNELS = ("irwin_cdr", "irwin", "tb", "tbb", "bt", "brightness_temperature", "cmi", "ir")
TIME_KEYS = ("time_coverage_start", "start_time", "time_start", "observation_time",
             "datetime", "utc", "time_utc", "time_coverage_end", "time")
UTC = timezone.utc


def is_grid(path):
    return str(path).lower().endswith(EXTENSIONS)


def text(value):
    item = np.asarray(value).reshape(-1)[0]
    return (item.decode(errors="replace") if isinstance(item, bytes) else str(item)).strip("\0 ")


def timestamp(value):
    value = re.sub(r"\s*(?:UTC|GMT|Z)$", "", text(value), flags=re.I).strip()
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        # GridSat, HURSAT, and compact YYYYMMDD_HHMM filenames.
        for match in re.finditer(r"(?<!\d)((?:19|20)\d{2})[._-]?(\d\d)[._-]?(\d\d)"
                                 r"[Tt._ -]?(\d\d)(?:[:_]?(\d\d)(\d\d)?)?(?!\d)", value):
            try:
                return datetime(*map(int, match.groups("0")), tzinfo=UTC)
            except ValueError:
                continue
        return None
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def unpack(raw, attrs):
    raw = np.asarray(raw)
    missing = ~np.isfinite(raw)
    for key in ("_FillValue", "missing_value"):
        if key in attrs:
            missing |= np.isin(raw, attrs[key])
    scaled = "scale_factor" in attrs or "add_offset" in attrs

    def is_unpacked_bound(value):
        return scaled and raw.dtype.kind in "iu" and np.asarray(value).dtype.kind == "f"

    def check_bounds(target, unpacked):
        bad = np.zeros(target.shape, dtype=bool)
        if "valid_range" in attrs and is_unpacked_bound(attrs["valid_range"]) == unpacked:
            lo, hi = np.ravel(attrs["valid_range"])
            bad |= (target < lo) | (target > hi)
        for key, compare in (("valid_min", np.less), ("valid_max", np.greater)):
            if key in attrs and is_unpacked_bound(attrs[key]) == unpacked:
                bad |= compare(target, np.ravel(attrs[key])[0])
        return bad

    missing |= check_bounds(raw, False)
    values = raw.astype(float)
    values[missing] = np.nan
    values = values*np.ravel(attrs.get("scale_factor", 1))[0] + np.ravel(attrs.get("add_offset", 0))[0]
    values[check_bounds(values, True)] = np.nan
    return values


def temperatures(raw, attrs):
    values = unpack(raw, attrs)
    units = text(attrs.get("units", "")).lower()
    valid = values[np.isfinite(values)]
    if units.endswith(("k", "kelvin", "kelvins")) or (
            "c" not in units and valid.size and np.median(valid) > 110):
        values -= 273.15
    return values


def times(fields, metadata, path):
    for key in ("time", "t", "utc"):
        if key not in fields:
            continue
        data, attrs = fields[key]
        raw = np.ravel(data[...])
        if raw.dtype.kind in "SUM":
            result = [timestamp(v) for v in raw]
        else:
            units = text(attrs.get("units", ""))
            match = re.match(r"(seconds?|secs?|s|minutes?|mins?|hours?|hrs?|h|days?|d)\s+since\s+(.+)",
                             units, re.I)
            origin = timestamp(match[2]) if match else None
            if origin:
                factor = {"s": 1, "m": 60, "h": 3600, "d": 86400}[match[1][0].lower()]
                result = [origin+timedelta(seconds=v*factor) if np.isfinite(v) else None
                          for v in unpack(raw, attrs)]
            else:
                result = [timestamp(str(int(v))) if np.isfinite(v) else None for v in raw]
        if any(result):
            return result
    for key in TIME_KEYS:
        if key in metadata and (dt := timestamp(metadata[key])):
            return [dt]
    return [timestamp(Path(path).name)]


@contextmanager
def datasets(path):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            names = {k.lower(): k for k in archive.files}
            metadata = {k: archive[names[k]] for k in TIME_KEYS if k in names}
            fields = {}
            for k in (*CHANNELS, "lat", "latitude", "lon", "longitude", "time", "t", "utc"):
                if k not in names:
                    continue
                attrs = {}
                for attr in ("units", "_FillValue", "missing_value", "valid_range", "valid_min",
                             "valid_max", "scale_factor", "add_offset"):
                    for prefix in ((k+"_", "") if k in CHANNELS else (k+"_",)):
                        name = (prefix+attr).lower()
                        if name in names:
                            attrs[attr] = archive[names[name]]
                            break
                fields[k] = archive[names[k]], attrs
            yield fields, metadata
        return
    opener = {".gz": gzip.open, ".bz2": bz2.open}.get(path.suffix.lower(), open)
    with opener(path, "rb") as stream:
        magic = stream.read(4)
        if magic.startswith(b"CDF"):
            from ascat_nrt import classic
            attrs = {}
            # A memory map backs the packed views of uncompressed global CDFs.
            if opener is open:
                source = np.memmap(path, mode="r", dtype="u1")
                variables = classic(source, None, attrs, stream=stream)
            else:
                variables = classic(magic+stream.read(), None, attrs)
            fields = {k.lower(): (v, a) for k, v, a in variables}
            yield fields, {k.lower(): v for k, v in attrs.items()}
        elif magic == b"\x89HDF":
            import h5py
            source = path if opener is open else BytesIO(magic+stream.read())
            with h5py.File(source, "r") as h:
                fields = {}

                def collect(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        fields[name.split("/")[-1].lower()] = obj, dict(obj.attrs)

                h.visititems(collect)
                yield fields, {k.lower(): v for k, v in h.attrs.items()}
        else:
            raise ValueError("不支持的网格红外文件格式")


def brackets(axis, targets):
    order = np.argsort(axis)
    sorted_axis = axis[order]
    unique = np.r_[True, np.diff(sorted_axis) > 1e-8] & np.isfinite(sorted_axis)
    order, sorted_axis = order[unique], sorted_axis[unique]
    if len(order) < 2:
        raise ValueError("经纬轴至少需要两个有效坐标")
    lo = max(0, np.searchsorted(sorted_axis, targets.min())-1)
    hi = min(len(order), np.searchsorted(sorted_axis, targets.max(), side="right")+1)
    if hi-lo < 2:
        raise ValueError("目标窗口超出网格覆盖")
    window = sorted_axis[lo:hi]
    i = (np.searchsorted(window, targets)-1).clip(0, len(window)-2)
    gap = window[i+1]-window[i]
    fraction = (targets-window[i])/gap
    valid = (fraction >= 0) & (fraction <= 1)
    # Never interpolate across the empty side of a regional longitude grid.
    valid &= gap <= min(180, 4*np.median(np.diff(sorted_axis)))
    return order[lo:hi], i, fraction, valid


def regular(read, attrs, y, x, lat, lon):
    rows, i, fy, vy = brackets(y, lat)
    cols, j, fx, vx = brackets(x, lon)
    # Split a wrapped window into contiguous hyperslabs, also for descending axes.
    def slab(indices):
        return slice(indices.min(), indices.max()+1)

    parts = []
    for block in np.split(cols, np.flatnonzero(np.abs(np.diff(cols)) != 1)+1):
        raw = read(slab(rows), slab(block))
        parts.append(raw[np.ix_(rows-rows.min(), block-block.min())])
    z = temperatures(np.concatenate(parts, axis=1), attrs)
    out = np.zeros_like(lat, dtype=float)
    for r, wy in ((i, 1-fy), (i+1, fy)):
        for c, wx in ((j, 1-fx), (j+1, fx)):
            weight = wy*wx
            out += np.where(weight == 0, 0., weight*z[r, c])
    return np.where(vy & vx, out, np.nan)


def curved(read, attrs, y, x, lat, lon):
    # Estimate pixel spacing in local geographic coordinates. Bin source pixels
    # so each output point only needs a bounded neighborhood search.
    scale = max(.01, np.cos(np.radians(lat.mean())))
    x, lon = x*scale, lon*scale
    spacing = np.nanmedian([np.nanmedian(np.hypot(np.diff(y, axis=d), np.diff(x, axis=d)))
                            for d in (0, 1)])
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("无效曲线网格")
    width = 1.6*spacing
    mask = ((y >= lat.min()-width) & (y <= lat.max()+width) &
            (x >= lon.min()-width) & (x <= lon.max()+width))
    r, c = np.nonzero(mask)
    if not len(r):
        raise ValueError("目标窗口超出网格覆盖")
    raw = read(slice(r.min(), r.max()+1), slice(c.min(), c.max()+1))
    z = temperatures(raw[r-r.min(), c-c.min()], attrs)
    y, x = y[mask], x[mask]
    stride = int(400/width)+4

    def bins(a, b):
        return np.floor(a/width).astype(int)*stride + np.floor(b/width).astype(int)

    keys = bins(y, x)
    order = keys.argsort()
    keys = keys[order]
    targets = bins(lat, lon).ravel()
    unique, inverse = np.unique(targets, return_inverse=True)
    best = np.full(targets.size, width**2)
    out = np.full(targets.size, np.nan)
    for offset in (-stride, 0, stride):
        for shift in (-1, 0, 1):
            key = unique+offset+shift
            start = np.searchsorted(keys, key)
            count = np.searchsorted(keys, key, "right")-start
            for n in range(count.max()):
                idx = np.flatnonzero(count[inverse] > n)
                p = order[start[inverse[idx]]+n]
                dist = (y[p]-lat.ravel()[idx])**2 + (x[p]-lon.ravel()[idx])**2
                closer = dist < best[idx]
                best[idx[closer]] = dist[closer]
                out[idx[closer]] = z[p[closer]]
    return out.reshape(lat.shape)


class Infrared:
    def __init__(self, fields, metadata, path, target=None):
        channel = next((k for k in CHANNELS if k in fields and fields[k][0].ndim in (2, 3)), None)
        if not channel:
            raise ValueError("找不到二维或三维红外亮温变量")
        self.data, self.attrs = fields[channel]
        self.channel = channel
        stamps = times(fields, metadata, path)
        valid = [i for i, dt in enumerate(stamps) if dt]
        self.index = min(valid, key=lambda i: abs(stamps[i]-target)) if target and valid else next(iter(valid), 0)
        self.time = stamps[self.index]
        self.multitime = len(stamps) > 1
        self.axis = None
        shape = list(self.data.shape)
        if len(shape) == 3:
            if self.multitime and len(stamps) not in shape:
                raise ValueError("亮温与时间维度不一致")
            self.axis = shape.index(len(stamps)) if len(stamps) in shape else 0
            shape.pop(self.axis)
        elif self.multitime:
            raise ValueError("亮温与时间维度不一致")

        def coord(short, long):
            pair = fields.get(short, fields.get(long))
            if pair is None:
                raise ValueError("缺少网格经纬度")
            var, attrs = pair
            return unpack(var[self.index] if var.ndim == 3 else var[...], attrs)

        self.lat, self.lon = coord("lat", "latitude"), coord("lon", "longitude")
        if self.lat.ndim == self.lon.ndim == 1:
            expected = (self.lat.size, self.lon.size)
        elif self.lat.ndim == 2 and self.lat.shape == self.lon.shape:
            expected = self.lat.shape
        else:
            raise ValueError("经纬网格维度不匹配")
        self.transpose = tuple(shape) != expected
        if self.transpose and tuple(shape[::-1]) != expected:
            raise ValueError("红外亮温与经纬网格不匹配")

    def read(self, rows, cols):
        index = [cols, rows] if self.transpose else [rows, cols]
        if self.axis is not None:
            index.insert(self.axis, self.index)
        raw = self.data[tuple(index)]
        return raw.T if self.transpose else raw

    def sample(self, lat, lon):
        lat, lon = np.broadcast_arrays(lat, lon)
        origin = float(lon.flat[lon.size//2])

        def wrap(x):
            return (x-origin+180) % 360-180

        sampler = regular if self.lat.ndim == 1 else curved
        return sampler(self.read, self.attrs, self.lat, wrap(self.lon), lat, wrap(lon))


@contextmanager
def open_grid(path, target=None):
    with datasets(path) as (fields, metadata):
        yield Infrared(fields, metadata, path, target)
