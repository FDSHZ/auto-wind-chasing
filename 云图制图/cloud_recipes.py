"""AHI 反射率（无量纲）和亮温（摄氏度）的云图配方。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import zlib

import numpy as np

CUTS = np.array([-80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 9], "f4")
GRAY = [85, 135, 255, 0, 160, 110, 60, 202, 242]
LEVELS = ("CDG", "CMG", "W", "B", "LG", "MG", "DG", "OW", "WMG")
# 暖端到冷端，颜色表与图例共用同一组锚点。
OTT = ((30, 15, 22, 33), (10, 44, 53, 66), (-15, 96, 113, 132),
       (-30, 30, 54, 131), (-40, 26, 126, 226), (-47, 61, 235, 251),
       (-54, 7, 182, 120), (-60, 249, 239, 53), (-66, 255, 104, 35),
       (-71, 188, 20, 39), (-75, 51, 4, 23), (-80, 255, 251, 249),
       (-85, 200, 63, 200), (-89, 95, 26, 154), (-92, 250, 180, 233),
       (-95, 138, 253, 255))
AWV = ((-5, 24, 16, 16), (-18, 88, 48, 27), (-28, 183, 111, 40),
       (-34, 236, 234, 157), (-42, 126, 213, 177), (-50, 41, 164, 198),
       (-55, 34, 103, 176), (-61, 25, 42, 117), (-69, 241, 250, 255),
       (-77, 177, 63, 181), (-85, 76, 242, 255))


@dataclass
class Product:
    rgb: np.ndarray
    stats: dict
    legend: dict | None = None


def bd_gray(t):
    t = np.asarray(t, "f4")
    value = np.asarray(GRAY, "f4")[np.searchsorted(CUTS, t, side="right")]
    value = np.where(t >= -30.5, 202-93*(t+30.5)/39.5, value)
    value = np.where(t >= 9, np.maximum(48, 242-194*(t-9)/21), value)
    return np.rint(np.where(np.isfinite(t), value, 32)).astype("u1")


def _mono(gray):
    return np.repeat(gray[..., None], 3, axis=-1)


def _color(t, anchors):
    ramp = np.asarray(anchors, "f4")
    warm, cold = ramp[0, 0], ramp[-1, 0]
    steps = int(warm-cold)*10
    axis = np.linspace(warm, cold, steps+1, dtype="f4")
    lut = np.empty((len(axis), 3), "f4")
    for a, b in zip(ramp, ramp[1:]):
        sel = (axis <= a[0]) & (axis >= b[0])
        f = (axis[sel, None]-a[0]) / (b[0]-a[0])
        lut[sel] = a[1:] + f * (b[1:]-a[1:])
    lut = np.rint(lut).astype("u1")
    index = np.where(np.isfinite(t), (warm-t)*10, 0)
    rgb = lut[np.clip(np.rint(index), 0, steps).astype("i4")]
    rgb[~np.isfinite(t)] = (26, 32, 41)
    return rgb, dict(lut=lut, warm=int(warm), cold=int(cold))


def _smooth(low, high, x):
    v = np.clip((x-low)/(high-low), 0, 1)
    return v*v*(3-2*v)


def _blur(x):
    """可分离二项式核，边缘复制，无负权重。"""
    p = np.pad(x, ((0, 0), (1, 1)), mode="edge")
    x = (p[:, :-2] + 2*x + p[:, 2:]) * 0.25
    p = np.pad(x, ((1, 1), (0, 0)), mode="edge")
    return (p[:-2] + 2*x + p[2:]) * 0.25


def _visible(reflectance, zenith, enhanced):
    mu = np.cos(np.deg2rad(np.asarray(zenith, "f4")))
    r = np.clip(reflectance / np.maximum(mu, np.float32(0.139173101)), 0, 1.25)
    u = np.clip(r / np.float32(1.06), 0, 1.0)
    v = 0.62*np.sqrt(u) + 0.38*u
    if enhanced:
        # 压暗中低反照率背景，用五次平滑 S 曲线大幅拉开 CDO 高反照率端斜率，仅在亮云内部叠加微纹理。
        low = 0.42 * np.power(np.clip(r / np.float32(0.58), 0, 1.0), 0.78)
        t = np.clip((r - np.float32(0.58)) / np.float32(0.56), 0, 1.0)
        high = 0.42 + 0.54 * (t*t*t*(t*(t*6 - 15) + 10))
        v = np.where(r <= 0.58, low, high)
        mask = _smooth(0.55, 0.75, r)
        valid = np.isfinite(r)
        blurred = _blur(_blur(np.where(valid, r, 0)))
        if not valid.all():
            weights = _blur(_blur(valid.astype("f4")))
            np.divide(blurred, weights, out=blurred, where=weights > 0)
        detail = r-blurred
        gain = mask * (1-_smooth(0.025, 0.12, np.abs(detail)))
        v += np.clip(2.4*detail, -0.042, 0.042)*gain
    return _mono(np.rint(255*np.where(np.isfinite(v), np.clip(v, 0, 1), 0)).astype("u1"))


@lru_cache(maxsize=1)
def _landmask():
    path = Path(__file__).resolve().parents[1] / "自动德法" / "landmask.zlib"
    rows = np.frombuffer(zlib.decompress(path.read_bytes()), "u1").reshape(2400, 300).copy()
    np.bitwise_xor.accumulate(rows, axis=0, out=rows)
    return np.unpackbits(rows, axis=1).astype(bool)


def _domain(lat, lon):
    return (lat >= -60) & (lat < 60) & (lon >= 80) & (lon < 200)


def land_grid(lat, lon):
    lat, lon = np.broadcast_arrays(np.asarray(lat, "f4"), np.mod(np.asarray(lon, "f4"), 360))
    valid = _domain(lat, lon)
    land = np.zeros(valid.shape, bool)
    if not valid.any():
        return land
    mask = _landmask()
    y = np.clip((60 - lat[valid]) * 20 - 0.5, 0, 2399)
    x = np.clip((lon[valid] - 80) * 20 - 0.5, 0, 2399)
    r0 = np.floor(y).astype("i4")
    c0 = np.floor(x).astype("i4")
    r1 = np.minimum(r0 + 1, 2399)
    c1 = np.minimum(c0 + 1, 2399)
    dy, dx = y - r0, x - c0
    interp = ((1 - dy) * ((1 - dx) * mask[r0, c0] + dx * mask[r0, c1])
              + dy * ((1 - dx) * mask[r1, c0] + dx * mask[r1, c1]))
    land[valid] = interp >= 0.5
    return land


def coastline(lat, lon, valid=None):
    """仅标陆侧像素，排除掩膜覆盖范围边缘及无数据边缘。"""
    land = land_grid(lat, lon)
    inside = _domain(np.asarray(lat), np.mod(lon, 360))
    if valid is not None:
        inside &= valid
    coast = np.zeros_like(land)
    for axis in (0, 1):
        a, b = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        if axis:
            a, b = a[::-1], b[::-1]
        edge = (land[a] ^ land[b]) & inside[a] & inside[b]
        coast[a] |= edge & land[a]
        coast[b] |= edge & land[b]
    return coast


def overlay_coast(rgb, lat, lon, valid=None):
    mask = coastline(lat, lon, valid)
    if not mask.any():
        return
    base = rgb[mask].astype("f4")
    luma = 0.299*base[:, 0] + 0.587*base[:, 1] + 0.114*base[:, 2]
    ink = np.where((luma > 190)[:, None], np.array([45, 52, 60], "f4"),
                   np.array([250, 252, 255], "f4"))
    rgb[mask] = np.rint(0.18*base + 0.82*ink)


def _pseudo(b7, t, b15, lat, lon, dx, blue):
    valid = np.isfinite(t)
    temp = np.where(valid, t, 28)
    split = np.where(np.isfinite(b15), temp-b15, 0)
    water = np.where(np.isfinite(b7), temp-b7, 0)
    sea = 28 - 27*_smooth(12, 60, np.abs(np.asarray(lat, "f4")))
    low = _smooth(0.45, 4.5, water-0.23*np.maximum(split, 0))
    low = 0.055 + 0.55*low + 0.23*_smooth(3, 28, sea-temp)
    # 冷云顶的温度梯度作为高度梯度代理，沿西北–东南模拟侧光，仅作用于深厚不透明冷云。
    smooth = _blur(_blur(temp))
    padded = np.pad(smooth, 1, mode="edge")
    slope = (padded[2:, 2:] - padded[:-2, :-2]) / (2.828427*dx)
    opaque = _smooth(35, 62, -temp) * (1 - 0.82*_smooth(1.5, 4.5, split))
    shade = 0.105*np.tanh(slope*1.5)*opaque
    high = 0.34 + 0.60*_smooth(-4, 84, -temp) + shade
    high *= 1 - 0.37*_smooth(1, 6, split)
    v = high + (low-high)*_smooth(-20, 5, temp)
    rgb = _mono(np.rint(255*np.clip(v, 0, 1)).astype("u1"))
    if blue:
        weight = (1-_smooth(0.06, 0.29, v)) * (~land_grid(lat, lon))
        blend = (0.72 * weight)[..., None]
        rgb = np.rint(rgb * (1 - blend) + np.array([10, 34, 72], "f4") * blend).clip(0, 255).astype("u1")
    rgb[~valid] = 0
    return rgb


def _has_eye_wall(t, valid, dx, eye_temp):
    h, w = t.shape
    if min(h, w) < 16 or min(h, w) * dx < 240:
        return True
    y = (np.arange(h, dtype="f4") - (h-1)/2) * dx
    x = (np.arange(w, dtype="f4") - (w-1)/2) * dx
    yy, xx = np.broadcast_arrays(y[:, None], x[None, :])
    dist2 = yy*yy + xx*xx
    ring = valid & (dist2 >= 25**2) & (dist2 <= 120**2)
    if not ring.any():
        return False
    ring_vals = t[ring]
    if float(np.median(ring_vals)) > eye_temp - 10.0:
        return False
    angles = np.arctan2(yy[ring], xx[ring])
    sector = np.clip(((angles + np.pi) / (2*np.pi) * 8).astype("i4"), 0, 7)
    valid_sectors = 0
    cold_sectors = 0
    for s in range(8):
        vals = ring_vals[sector == s]
        if vals.size:
            valid_sectors += 1
            if float(vals.min()) <= -30.5:
                cold_sectors += 1
    return valid_sectors > 0 and cold_sectors >= 0.75 * valid_sectors


def _extremes(t, dx, name=None):
    valid = np.isfinite(t)
    stats = {"Tmin": float(t[valid].min()) if valid.any() else None}
    if name:
        radius = 60 if name == "Teye" else 150
        h, w = t.shape
        y = (np.arange(h, dtype="f4")-(h-1)/2)*dx
        x = (np.arange(w, dtype="f4")-(w-1)/2)*dx
        inner = valid & ((y[:, None]**2 + x**2) <= radius**2)
        if inner.any():
            peak = float(t[inner].max())
            if name != "Teye" or _has_eye_wall(t, valid, dx, peak):
                stats[name] = peak
        elif name != "Teye":
            stats[name] = None
        if name == "Teye" and "Teye" not in stats and valid.any():
            stats["Tmax"] = float(t[valid].max())
    return stats


def render_recipe(kind, bands, *, dx_km, lat=None, lon=None, zenith=None):
    kind = kind.upper()
    b = {key: np.asarray(value, "f4") for key, value in bands.items()}
    if kind == "BD":
        return Product(_mono(bd_gray(b[13])), _extremes(b[13], dx_km, "Teye"),
                       dict(levels=LEVELS, cuts=CUTS, gray=GRAY))
    if kind in ("VIS", "EVIS"):
        if zenith is None:
            raise ValueError("可见光需要逐像素太阳天顶角")
        return Product(_visible(b[3], zenith, kind == "EVIS"), {})
    if kind in ("PVIS", "PVISB"):
        rgb = _pseudo(b[7], b[13], b[15], lat, lon, dx_km, kind == "PVISB")
        return Product(rgb, _extremes(b[13], dx_km))
    if kind == "AWV":
        t = np.zeros_like(next(iter(b.values())))
        count = np.zeros_like(t)
        for band in (8, 9, 10):
            if band in b:
                ok = np.isfinite(b[band])
                np.add(t, b[band], out=t, where=ok)
                count += ok
        t[count == 0] = np.nan
        np.divide(t, count, out=t, where=count > 0)
        rgb, legend = _color(t, AWV)
        return Product(rgb, _extremes(t, dx_km, "WVmax"), legend)
    if kind == "OTT":
        rgb, legend = _color(b[13], OTT)
        return Product(rgb, _extremes(b[13], dx_km, "Teye"), legend)
    raise ValueError(f"未知图种：{kind}")
