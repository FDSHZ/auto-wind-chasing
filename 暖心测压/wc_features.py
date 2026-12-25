"""葵花 8/9 暖心定心与极坐标特征。移植自 H9dP V1 和 v1_features_geo.cpp。"""

from dataclasses import dataclass
from functools import lru_cache
import math
import platform

import numpy as np


FRAMES = 6
CROP_SIZE = 500
RADII = (1, 2, 3, 5, 7, 10, 14, 19, 25, 33, 44, 58, 76, 98, 126, 160, 198, 228)
NR = len(RADII)
ANGLES = 96
CHANNELS = 4
STEP = 2 * math.pi / ANGLES
GROUP_NAMES = ("eye", "wall", "relief", "waves", "motion", "sector")
GROUP_DIMS = (320, 400, 320, 288, 60, 672)
_HALF = 64
_SIDE = 2 * _HALF + 1
_LAST = CROP_SIZE - 1
_FUSED = platform.system() == "Darwin" and platform.machine() == "arm64"


@dataclass
class Crop:
    """温度按 round(K * 100 - 15000) 编码，缺测填 10000 并清除有效位。"""

    temperature: np.ndarray  # (B08, B09, B10, B16) × 500 × 500, int16
    valid: np.ndarray        # 500 × 500, uint8 (0/1) 或 bool
    x: float
    y: float
    minutes: float

    def mirrored(self):
        return Crop(self.temperature[:, ::-1, :], self.valid[::-1], self.x, _LAST - self.y, self.minutes)


@dataclass
class AnchorB13:
    """仅锚帧使用，方向与四通道裁片一致，有效掩码独立。"""

    temperature: np.ndarray
    valid: np.ndarray

    @classmethod
    def from_kelvin(cls, kelvin):
        valid = np.isfinite(kelvin)
        t = np.full((CROP_SIZE, CROP_SIZE), 10000, dtype=np.int16)
        t[valid] = np.rint(kelvin[valid] * 100. - 15000.).clip(-32768, 32767).astype(np.int16)
        return cls(t, valid.astype(np.uint8))


@dataclass
class CenterDiag:
    init_x: float
    init_y: float
    wc_x: float
    wc_y: float
    offset_km: float
    fence_radius_px: float
    sealed_anchor: bool


@dataclass
class Features:
    minutes: np.ndarray
    groups: dict[str, np.ndarray]


def lround_int(v):
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


def nearbyint_int(v):
    return int(round(v))


def vza_deg(lat_deg, lon_deg, sub_lon_deg=140.7):
    """WGS84 椭球法线与地面到卫星视线的夹角。"""
    rs, req, rpol = 42164.0, 6378.137, 6356.7523
    rad = math.pi / 180
    phi, dl = lat_deg * rad, (lon_deg - sub_lon_deg) * rad
    sin_p, cos_p = math.sin(phi), math.cos(phi)
    e2 = 1 - rpol * rpol / (req * req)
    n = req / math.sqrt(1 - e2 * sin_p * sin_p)
    nx, ny = cos_p * math.cos(dl), cos_p * math.sin(dl)
    lx = rs - n * cos_p * math.cos(dl)
    ly = -n * cos_p * math.sin(dl)
    lz = -n * (1 - e2) * sin_p
    dot = (nx * lx + ny * ly + sin_p * lz) / math.sqrt(lx * lx + ly * ly + lz * lz)
    return math.acos(max(-1., min(1., dot))) / rad


_COS, _SIN = (np.array([fn(a * STEP) for a in range(ANGLES)]) for fn in (math.cos, math.sin))
_DU, _DV = (np.array(RADII)[:, None] * t for t in (_COS, _SIN))
_FOURIER = np.array([[fn(k * a * STEP) for a in range(ANGLES)]
                     for fn in (math.cos, math.sin) for k in range(1, 16)])
_WALL = {r: np.array([[lround_int(r * v) for v in t] for t in (_COS, _SIN)])
         for r in range(6, 45, 2)}
_FENCE_X, _FENCE_Y = np.stack([_WALL[r] for r in range(6, 33, 2)], axis=1)
_SHIFTS = (np.arange(-32, 33)[:, None] + np.arange(ANGLES)) % ANGLES


def wall_offsets(radius):
    return _WALL[radius]


@lru_cache(maxsize=4)
def _gaussian_plan(sigma):
    """保留原核与反射索引，并将重复索引合入快速卷积矩阵。"""
    radius = int(4 * sigma + 0.5)
    kernel = [math.exp(-0.5 * k * k / (sigma * sigma)) for k in range(-radius, radius + 1)]
    total = 0.
    for value in kernel:
        total += value
    row = np.arange(_SIDE)[:, None]
    col = row + np.arange(-radius, radius + 1)
    col = np.where(col < 0, -col - 1, np.where(col >= _SIDE, 2 * _SIDE - col - 1, col))
    matrix = np.zeros((_SIDE, _SIDE))
    kernel = np.array(kernel) / total
    np.add.at(matrix, (row, col), kernel)
    return matrix, col, kernel


def gaussian(patch, sigma):
    m = _gaussian_plan(sigma)[0]
    return (m @ patch) @ m.T


def _patch(crop, x, y, half, dual):
    """局部开窗，界外和无效点填 NaN。返回未加 150 K 的亮温。"""
    side = 2 * half + 1
    result = np.full((side, side), np.nan)
    x0, y0 = max(x - half, 0), max(y - half, 0)
    x2, y2 = min(x + half + 1, CROP_SIZE), min(y + half + 1, CROP_SIZE)
    if x2 <= x0 or y2 <= y0:
        return result
    sl = np.s_[y0:y2, x0:x2]
    band = crop.temperature if crop.temperature.ndim == 2 else crop.temperature[3]
    t = band[sl].astype(float)
    if dual:
        t += crop.temperature[2][sl]
        t *= 0.005
    else:
        t *= 0.01
    dst = result[y0-y+half:y2-y+half, x0-x+half:x2-x+half]
    np.copyto(dst, t, where=crop.valid[sl].astype(bool))
    return result


def warm_contrast(crop, x, y, *, _points=None):
    warm = _patch(crop, x, y, _HALF, True)
    support = np.isfinite(warm)
    warm[~support] = 0
    patches = np.stack((support, warm))
    if _points is not None:
        # 并列极值附近按 C++ 核顺序逐项累加，消除矩阵乘法重排对定心的影响。
        iy, ix = _points
        rows, inverse = np.unique(iy, return_inverse=True)
        support = support[iy, ix]
        patches = patches.transpose(1, 2, 0).copy()
    filtered = []
    for sigma in (1.5, 4., 9., 18.):
        if _points is None:
            w, f = gaussian(patches, sigma)
        else:
            _, col, kernel = _gaussian_plan(sigma)
            vertical = patches[col[rows].T]
            tmp = np.multiply(vertical, kernel[:, None, None, None], order="C").sum(axis=0)
            horizontal = tmp[inverse, col[ix].T]
            w, f = np.multiply(horizontal, kernel[:, None, None], order="C").sum(axis=0).T
        support &= w > 0.85
        f /= np.maximum(w, 1e-8)
        filtered.append(f)
    a, b, c, base = filtered
    return np.where(support, ((a - base) + (b - base) + (c - base)) / 3, np.nan)


def _contrast_peak(crop, x, y, dy, dx, penalty=0.):
    """候选按原扫描顺序排列。仅对浮点舍入范围内的近似并列者复算。"""
    patch = warm_contrast(crop, x, y)
    points = dy + _HALF, dx + _HALF
    scores = patch[points] - penalty
    scores[~np.isfinite(scores)] = -np.inf
    best = scores.argmax()
    if not np.isfinite(scores[best]):
        return x, y
    tied = np.flatnonzero(scores >= scores[best] - 1e-10)
    if len(tied) > 1:
        selected = tuple(index[tied] for index in points)
        exact = warm_contrast(crop, x, y, _points=selected)
        scores[tied] = exact - np.broadcast_to(penalty, scores.shape)[tied]
        scores[~np.isfinite(scores)] = -np.inf
        best = scores.argmax()
    return x + int(dx[best]), y + int(dy[best])


def warm_core_orig(crop):
    x, y = nearbyint_int(crop.x - 0.5), nearbyint_int(crop.y - 0.5)
    i, j = np.mgrid[-22:23, -22:23]
    r2 = i*i + j*j
    inside = r2 <= 484
    return _contrast_peak(crop, x, y, i[inside], j[inside], 0.009 * r2[inside])


def _fields(crop, anchor_b13, x, y, half):
    t16 = _patch(crop, x, y, half, False) + 150.
    dual = _patch(crop, x, y, half, True) + 150.
    ir = _patch(anchor_b13, x, y, half, False) + 150. if anchor_b13 is not None else None
    return t16, dual, ir


def _ring(image, x, y, radius):
    dx, dy = wall_offsets(radius)
    return image[y + dy, x + dx]


def _p25(ring):
    n = np.isfinite(ring).sum(axis=-1, keepdims=True)
    q = np.take_along_axis(np.sort(ring, axis=-1), n // 4, axis=-1)[..., 0]
    return np.where(n[..., 0] >= 63, q, np.nan)


def _closed_wall(ring, limit, depth):
    sectors = (ring <= limit).reshape(*ring.shape[:-1], 8, 12).sum(axis=-1)
    cold = sectors.sum(axis=-1)
    hit = (sectors.min(axis=-1) >= 8) & (cold >= 77) & ((ring <= depth).sum(axis=-1) >= 48)
    return np.where(hit, cold, 0)


def capture_eye(crop, anchor_b13=None):
    """按行优先搜索，每个候选只取最小闭合半径，等分时保留首个。"""
    cx, cy = lround_int(crop.x), lround_int(crop.y)
    half = 28 + 44
    t16, dual, ir = _fields(crop, anchor_b13, cx, cy, half)
    if not np.any(t16 <= 210.) and (ir is None or not np.any(ir <= 213.15)):
        return None

    y, x = np.mgrid[max(0, math.ceil(crop.y - 28)):min(CROP_SIZE, math.floor(crop.y + 28) + 1),
                    max(0, math.ceil(crop.x - 28)):min(CROP_SIZE, math.floor(crop.x + 28) + 1)]
    distance = np.hypot(x - crop.x, y - crop.y)
    inside = distance <= 28.
    x, y = x[inside], y[inside]
    u, v = x - cx + half, y - cy + half
    peak = t16[v, u]
    window = ir[v, u] if ir is not None else np.full_like(peak, np.nan)
    classic = peak >= 243.15
    b10 = crop.temperature[2, y, x] * .01 + 150.
    relative = (distance[inside] <= 16.) & (peak >= 218.15) & (b10 >= 221.5)
    if ir is not None:
        relative &= window >= 223.15

    scores = np.full(peak.shape, -np.inf)
    for r in range(6, 45, 2):
        idx = np.flatnonzero((classic | (relative & (r <= 18))) & ~np.isfinite(scores))
        if not idx.size:
            break
        i, j = u[idx, None], v[idx, None]
        p, w = peak[idx, None], window[idx, None]
        ring = _ring(t16, i, j, r)
        limit = np.minimum(228., p - 25.) if r <= 24 else 213.15
        cold = np.where(classic[idx], _closed_wall(ring, limit, 210.), 0)
        if r > 24:
            inner = 2 * ((r + 2) // 4)
            broad = (_ring(t16, i, j, inner) >= .5 * (210. + p)).sum(axis=1) >= 77
            if ir is not None:
                b = _ring(ir, i, j, r)
                ok = (w[:, 0] >= 248.15) & (w[:, 0] - _p25(b) >= 30.)
                cold = np.maximum(cold, np.where(ok, _closed_wall(b, 218., 213.15), 0))
                broad |= (_ring(ir, i, j, inner) >= .5 * (210. + w)).sum(axis=1) >= 77
            cold[~broad] = 0
        elif r <= 18 and relative[idx].any():
            if ir is not None:
                b = _ring(ir, i, j, r)
                count = _closed_wall(b, np.clip(w - 22., 210., 222.), 208.)
                ok = (w[:, 0] - _p25(b) >= 24.) & (p[:, 0] - _p25(ring) >= 12.)
                count[~ok] = 0
            else:
                count = _closed_wall(ring, np.clip(p - 18., 210., 220.), 208.)
            net = dual[v[idx], u[idx]] - _p25(_ring(dual, i, j, r))
            ok = relative[idx] & (net >= (14. if ir is not None else 16.))
            cold = np.maximum(cold, np.where(ok, count, 0))
        hit = idx[cold > 0]
        effective = np.fmax(peak[hit], window[hit] - 10.)
        scores[hit] = np.minimum(effective, 265.) - r - .25 * (96 - cold[cold > 0])
    if not np.isfinite(scores).any():
        return None
    best = scores.argmax()
    return int(x[best]), int(y[best])


def _contrast(crop, x, y, radius):
    # 按核顺序计算候选及其四邻域，避免矩阵乘法重排改变并列峰。
    points = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1) + _HALF
    return warm_contrast(crop, x, y, _points=points).reshape(2 * radius + 1, -1)


def _delta(left, center, right):
    curvature = left + right - 2 * center
    if not math.isfinite(curvature) or curvature >= -1e-6:
        return 0.
    delta = .5 * (left - right) / curvature
    return 0. if abs(delta) < 1e-12 else min(.5, max(-.5, delta))


def _fit(patch, dx, dy):
    h = len(patch) // 2
    i, j = h + dy, h + dx
    return _delta(*patch[i, j-1:j+2]), _delta(*patch[i-1:i+2, j])


def warm_core_geo(crop, anchor_b13=None):
    cx, cy = crop.x, crop.y
    seed = capture_eye(crop, anchor_b13)
    x1, y1 = seed if seed is not None else (lround_int(cx), lround_int(cy))
    dual = _patch(crop, x1, y1, 32, True) + 150.
    rings = dual[32 + _FENCE_Y, 32 + _FENCE_X]
    n = np.isfinite(rings).sum(axis=1)
    rings.sort(axis=1)
    p25 = np.where(n >= 63, rings[np.arange(len(n)), n // 4], np.inf)
    coverage = np.count_nonzero(rings <= p25[:, None] + 2., axis=1)
    best = np.lexsort((-coverage, p25))[0]
    wall_min = float(p25[best])
    fence = min(24, 6 + 2 * int(best)) if wall_min < 228. else 24
    if seed is None or not math.isfinite(wall_min):
        return CenterDiag(cx, cy, cx, cy, 0., float(fence), True)

    threshold = 0.5 * (wall_min + float(dual[32, 32]))
    stack, disc = [(0, 0)], []
    seen = bytearray(49 * 49)
    total = sx = sy = 0.
    while stack:
        dx, dy = stack.pop()
        if dx*dx + dy*dy > fence*fence:
            continue
        i = (dy + 24) * 49 + dx + 24
        if seen[i]:
            continue
        seen[i] = 1
        t = float(dual[32 + dy, 32 + dx])
        if not t > threshold:
            continue
        disc.append((dx, dy))
        w = min(t - threshold, 6.)
        total += w
        sx += w * dx
        sy += w * dy
        stack.extend(((dx+1, dy), (dx-1, dy), (dx, dy+1), (dx, dy-1)))

    x, y = x1, y1
    if len(disc) >= math.pi * 12 * 12:
        x += sx / total
        y += sy / total
    elif disc:
        h = max(max(abs(dx), abs(dy)) for dx, dy in disc) + 1
        patch = _contrast(crop, x1, y1, h)
        best = -math.inf
        for dx, dy in disc:
            score = patch[h + dy, h + dx]
            if score > best:
                best, px, py = score, dx, dy
        if math.isfinite(best):
            ax, ay = _fit(patch, px, py)
            x, y = x1 + px + ax, y1 + py + ay
    return CenterDiag(cx, cy, x, y, 2 * math.hypot(x - cx, y - cy), float(fence), False)


def _offset(center):
    return center.wc_x - center.init_x, center.wc_y - center.init_y


def _graze_supported(crop, anchor_b13, u, v, patch, inside):
    """检查继承位置的局部暖峰与外围闭合性，保留 B13 峰供回退。"""
    t16, dual, ir = _fields(crop, anchor_b13, u, v, 32)
    h = len(patch) // 2
    max_wc = local_dual = local_b13 = local_b16 = -math.inf
    ir_peak = None
    for dx, dy in inside:
        i, j = 32 + dy, 32 + dx
        max_wc = max(max_wc, patch[h + dy, h + dx])
        local_b16 = max(local_b16, t16[i, j])
        local_dual = max(local_dual, dual[i, j])
        if ir is not None and ir[i, j] > local_b13:
            local_b13 = ir[i, j]
            ir_peak = dx, dy
    if local_b16 < 217.5 or (local_b13 < 221.15 if ir is not None else max_wc < 4.):
        return False, None

    for r in range(6, 33, 2):
        ring = _ring(dual, 32, 32, r)
        q = _p25(ring)
        if ir is not None:
            wall = _ring(ir, 32, 32, r)
            delta = local_b13 - _p25(wall)
            if delta >= 18. and local_dual - q >= 12. and _closed_wall(wall, 222., 208.):
                break
            if not (max_wc >= 4. and delta >= 16.):
                continue
        elif not local_dual - q >= 12.:
            continue
        if (q < 224. and ((ring <= 226.).reshape(8, 12).sum(axis=1) >= 7).all()
                or _closed_wall(_ring(t16, 32, 32, r), 224., 210.)
                or ir is not None and _closed_wall(wall, 224., 213.15)):
            break
    else:
        return False, None
    if ir_peak is None:
        return True, None
    dx, dy = ir_peak
    ax, ay = _fit(ir, dx, dy)
    return True, (u + dx + ax, v + dy + ay)


def refine_history(crop, center, donor, *, reopen=False, anchor_b13=None):
    dx, dy = _offset(donor)
    x, y = crop.x + dx, crop.y + dy
    if reopen and not (0 <= x <= _LAST and 0 <= y <= _LAST):
        return
    x, y = min(_LAST, max(0., x)), min(_LAST, max(0., y))
    u, v = lround_int(x), lround_int(y)
    radius = 3 if reopen else 4
    h = radius + 1
    patch = _contrast(crop, u, v, h)
    inside = [(i, j) for j in range(-radius, radius + 1) for i in range(-radius, radius + 1)
              if math.hypot(u + i - x, v + j - y) <= radius]
    if reopen:
        supported, fallback = _graze_supported(crop, anchor_b13, u, v, patch, inside)
        if not supported:
            return
        if fallback is not None:
            x, y = fallback

    best = 3.
    for dx, dy in inside:
        i, j = h + dy, h + dx
        score = patch[i, j]
        if (score > best and score > patch[i, j-1] and score > patch[i, j+1]
                and score > patch[i-1, j] and score > patch[i+1, j]):
            best = score
            ax, ay = _fit(patch, dx, dy)
            x, y = u + dx + ax, v + dy + ay
    center.wc_x, center.wc_y, center.sealed_anchor = x, y, False
    center.offset_km = 2 * math.hypot(x - crop.x, y - crop.y)


def _reopen_anchor(crops, diagnostics, donors, anchor_b13):
    last = donors[-1]
    if crops[-1].minutes - crops[last].minutes > 35.:
        return
    donor = diagnostics[last]
    if any(math.dist(_offset(donor), _offset(diagnostics[i])) <= 6. for i in donors[:-1]):
        refine_history(crops[-1], diagnostics[-1], donor, reopen=True, anchor_b13=anchor_b13)


def polar_scan(crop, x, y):
    u, v = x + _DU, y + _DV
    inside = (u >= 0) & (u <= _LAST) & (v >= 0) & (v <= _LAST)
    c, line = u.clip(0, _LAST).astype(int), v.clip(0, _LAST).astype(int)
    c1, l1 = np.minimum(c + 1, _LAST), np.minimum(line + 1, _LAST)
    wx0, wy0 = 1 - (u - c), 1 - (v - line)
    wx1, wy1 = 1 - wx0, 1 - wy0
    w0, w1, w2, w3 = wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1

    def sample(a):
        return (a[..., line, c] * w0 + a[..., line, c1] * w1
                + a[..., l1, c] * w2 + a[..., l1, c1] * w3).astype(np.float32)

    ok = inside & (sample(crop.valid) >= np.float32(0.999))
    # Apple clang 在 ARM64 上将最后的乘加融合，只舍入一次。
    if _FUSED:
        bt = (sample(crop.temperature).astype(float) * float(np.float32(0.01)) + 150.).astype(np.float32)
    else:
        bt = sample(crop.temperature) * np.float32(0.01) + np.float32(150.)
    bt[:, ~ok] = np.nan
    return bt.astype(float)


def _ring_quantiles(planes):
    count = np.isfinite(planes).sum(axis=-1)
    planes.sort(axis=-1)
    pos = (count[..., None] - 1).clip(0) * np.array([.03, .2, .5, .8, .97])
    lo = pos.astype(int)
    a = np.take_along_axis(planes, lo, axis=-1)
    b = np.take_along_axis(planes, np.minimum(lo + 1, ANGLES - 1), axis=-1)
    quant = a + (b - a) * (pos - lo)
    quant[count < 63] = np.nan
    return quant


def polar_5band_quantiles(kelvin_5, valid_4, earth_mask, cx, cy):
    """锚帧使用未量化的亮温与双精度插值，B13 的有效性独立于四通道。"""
    angles = np.arange(ANGLES, dtype=float) * STEP
    radii = np.asarray(RADII)[:, None]
    u, v = cx + radii * np.cos(angles), cy + radii * np.sin(angles)
    inside = (u >= 0) & (u <= _LAST) & (v >= 0) & (v <= _LAST)
    x, y = u.clip(0, _LAST).astype(int), v.clip(0, _LAST).astype(int)
    x1, y1 = np.minimum(x + 1, _LAST), np.minimum(y + 1, _LAST)
    dx, dy = u - x, v - y
    w00, w10 = (1 - dx) * (1 - dy), dx * (1 - dy)
    w01, w11 = (1 - dx) * dy, dx * dy

    def sample(a):
        return (a[..., y, x] * w00 + a[..., y, x1] * w10
                + a[..., y1, x] * w01 + a[..., y1, x1] * w11)

    valid_13 = earth_mask.astype(bool) & np.isfinite(kelvin_5[3])
    ok = np.broadcast_to(inside & (sample(valid_4) >= .999), (5, NR, ANGLES)).copy()
    ok[3] = inside & (sample(valid_13) >= .999)
    ring = sample(np.where(np.isfinite(kelvin_5), kelvin_5, 0.))
    ring[~ok] = np.nan
    return _ring_quantiles(ring).astype(np.float32)


def texture(ring):
    planes = np.concatenate((ring, np.diff(ring, axis=0), ring[3:4] - ring[:1]))
    quant = _ring_quantiles(planes)
    base = quant[:, 9:12, 0].mean(axis=1)
    eye = quant[:, :8]
    # 沿首轴依方位累加，避免 BLAS 在恒温或对称环上改变接近零的谐波。
    products = np.multiply(ring.transpose(2, 0, 1)[..., None],
                           _FOURIER.T[:, None, None, :], order="C")
    re, im = np.split(products.sum(axis=0), 2, axis=-1)
    power = (re * re + im * im) / (ANGLES * ANGLES)
    waves = np.sqrt(np.add.reduceat(power, [0, 1, 3, 7], axis=-1))
    sector = ring[:, 4:].reshape(CHANNELS, 14, 12, 8).mean(axis=-1)
    rows = dict(eye=eye, wall=quant[:, 8:], relief=eye - base[:, None, None],
                waves=waves, sector=sector)
    return {key: row.astype(np.float32).ravel() for key, row in rows.items()}


def motion_features(a, b, dt):
    out = np.full((15, 4), np.nan, np.float32)
    if not 0 < dt <= 130:
        return out
    x = a - a.mean(axis=2, keepdims=True)
    y = b - b.mean(axis=2, keepdims=True)
    norm = np.sqrt((x*x).sum(axis=2) * (y*y).sum(axis=2))
    ok = np.isfinite(norm) & (norm > ANGLES * (0.35 * 0.35))
    # 每条环只算一次相关，复用到相邻三个半径。位移从负到正排列。
    corr = np.zeros((CHANNELS, NR, 65))
    dots = np.einsum("ip,isp->is", x[ok], y[ok][:, _SHIFTS])
    corr[ok] = dots / norm[ok, None]
    change = b - a
    for r in range(2, NR - 1):
        used = ok[:, r-1:r+2].sum()
        if not used:
            continue
        limit = int(np.clip(0.55 * dt / (STEP * RADII[r]), 2, 32))
        values = corr[:, r-1:r+2, 32-limit:33+limit].sum(axis=(0, 1))
        best = int(values.argmax())
        out[r-2, :3] = ((best - limit) * STEP * RADII[r] / dt, values[best] / used,
                        (values[best] - values[limit]) / used)
        delta = change[:, r]
        finite = delta[np.isfinite(delta)]
        if finite.size:
            out[r-2, 3] = np.median(finite) * 60 / dt
    return out


def describe_with_diag(crops, geo=True, anchor_b13=None):
    """按时间升序返回 (Features, 对应实有帧的 CenterDiag 列表)。"""
    crops = sorted(crops, key=lambda c: c.minutes)
    if not 1 <= len(crops) <= FRAMES:
        raise ValueError("需要 1 至 6 帧葵花数据")
    if anchor_b13 is not None and (anchor_b13.temperature.shape != (CROP_SIZE, CROP_SIZE)
                                   or anchor_b13.valid.shape != (CROP_SIZE, CROP_SIZE)):
        raise ValueError("需要 500×500 的 B13 温度和有效掩码")
    minutes = np.full(FRAMES, np.nan)
    groups = {name: np.full((FRAMES, dim), np.nan, np.float32)
              for name, dim in zip(GROUP_NAMES, GROUP_DIMS)}
    diagnostics = []
    for i, crop in enumerate(crops):
        if (not math.isfinite(crop.minutes) or not 0 <= crop.x < CROP_SIZE
                or not 0 <= crop.y < CROP_SIZE or (i and crop.minutes <= minutes[i-1])):
            raise ValueError("中心坐标越界、时间无效或扫描时间重复")
        if (crop.valid.shape != (CROP_SIZE, CROP_SIZE)
                or crop.temperature.shape != (CHANNELS, CROP_SIZE, CROP_SIZE)):
            raise ValueError("需要 4×500×500 温度和 500×500 有效掩码")
        minutes[i] = crop.minutes
        if geo:
            diag = warm_core_geo(crop, anchor_b13 if i == len(crops) - 1 else None)
        else:
            x, y = warm_core_orig(crop)
            diag = CenterDiag(crop.x, crop.y, x, y, 2 * math.hypot(x-crop.x, y-crop.y), 0., False)
        diagnostics.append(diag)
    if geo:
        # 只允许独立定心的帧提供位移，重开的锚帧和继承帧不再传递位移。
        donors = [j for j, d in enumerate(diagnostics) if not d.sealed_anchor]
        if diagnostics[-1].sealed_anchor and len(donors) >= 2:
            _reopen_anchor(crops, diagnostics, donors, anchor_b13)
        if not diagnostics[-1].sealed_anchor:
            for i, d in enumerate(diagnostics[:-1]):
                if d.sealed_anchor:
                    nearest = min(donors, key=lambda j: (abs(minutes[j] - minutes[i]), -j))
                    refine_history(crops[i], d, diagnostics[nearest])

    previous = None
    last_time = 0.
    for i, (crop, d) in enumerate(zip(crops, diagnostics)):
        if not crop.valid.any():
            continue
        ring = polar_scan(crop, d.wc_x, d.wc_y)
        for name, row in texture(ring).items():
            groups[name][i] = row
        dt = crop.minutes - last_time
        if previous is not None and 0 < dt <= 130:
            groups["motion"][i] = motion_features(previous, ring, dt).ravel()
        previous, last_time = ring, crop.minutes
    return Features(minutes, groups), diagnostics


def latest_ring_mean(feat, frame_idx, group_name, plane):
    row = feat.groups[group_name][frame_idx]
    if group_name == "wall":
        values = row.reshape(8, 10, 5)[plane, 1:4, 0]
    else:
        values = row.reshape(8, 8, 5)[plane, :3, 4]
    return float(values.mean(dtype=float))
