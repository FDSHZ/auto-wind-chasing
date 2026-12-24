"""H9V1MOD1 / H9V1MOD2 二进制模型与共享的实时、离线 GP 推理。"""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .wc_features import FRAMES, GROUP_DIMS, GROUP_NAMES, latest_ring_mean, vza_deg


STAT_NAMES = ("recent", "latest", "trend")
SEQ_GROUPS = ("waves", "sector")
SEQ_WIDTHS = (0.035, 0.14, 0.55)
SPLINE_WIDTHS = (0.7, 1.8)
KNOTS = np.linspace(-3., 3., 9)
LAT_FLOOR = 10.0
FLAG_LAT_LIN = 1
FLAG_LAT_M32 = 2
FLAG_AHI = 4
FLAG_LOO = 8
FLAG_LAT_BOUNDED = 16
FLAG_B13_EXT = 32
BOUNDED_LAT_FLAGS = FLAG_LAT_M32 | FLAG_LOO | FLAG_LAT_BOUNDED
B13_FLAGS = BOUNDED_LAT_FLAGS | FLAG_B13_EXT
DIAGS = ("b08_p95_c", "b09_p95_c", "b10_p95_c", "b13_p95_c", "b16_p95_c",
         "b13_max_c", "cdo_b13_p10_c", "b13_eye_minus_cdo_k", "b09_minus_b08_k",
         "b13_minus_b08_k", "b13_minus_b16_k", "eye_pixels_gt_0c")
B13_BLOCKS = (("b13_win", 134), ("b13_xband", 180), ("b13_vza", 16))


def _vza_gate(lat, lon):
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return math.nan
    theta = vza_deg(float(lat), float(lon))
    if theta <= 30.:
        return 0.
    u = 1. / math.cos(math.radians(min(theta, 60.))) - 1. / math.cos(math.radians(30.))
    return math.tanh(max(0., u) / .35)


def extract_b13_blocks_single(lat, lon, q, diags, n_blocks=3):
    """按环优先展开。五波段分位数先按交换格式舍入，再用双精度做差。"""
    q = np.asarray(q, dtype=np.float32).astype(np.float64)
    d = np.asarray(diags, dtype=np.float64)
    if not 1 <= n_blocks <= len(B13_BLOCKS) or q.shape != (5, 18, 5) or d.shape != (len(DIAGS),):
        raise ValueError("B13 块数、五波段分位数或诊断维度错误")
    cdo = (q[:, 9, 0] + q[:, 10, 0] + q[:, 11, 0]) / 3.
    w, cold, peak, p95 = q[3], cdo[3], d[5], d[3]
    win = np.concatenate((w.ravel(), (w[:8] - cold).ravel(),
                          [peak + 273.15, p95 + 273.15, d[7], peak - p95]))
    if n_blocks == 1:
        return (win,)

    diff = {b: w[:12] - q[b, :12] for b in (4, 2, 0)}
    cross = np.concatenate((
        *(diff[b][:8].ravel() for b in (4, 2, 0)),
        *(diff[b][8:12, ::2].ravel() for b in (4, 0)),
        *(diff[b][:8, 2::2].ravel() - (cold - cdo[b]) for b in (4, 0)),
        [d[10], d[9], peak - d[4], peak - d[2]]))
    if n_blocks == 2:
        return win, cross

    psi = np.array([
        np.maximum(0., 235. - cold), d[7], w[0, 4] - cold,
        peak - p95, peak + 273.15 - w[2, 2], w[0, 4] - w[3, 2],
        w[1, 4] - w[5, 2], w[0, 4] - w[0, 0], w[2, 4] - w[2, 0],
        peak - d[4], peak - d[0], *(w[:5:2, 4] - q[4, :5:2, 4]),
        np.maximum(0., 220. - w[4, 0]), np.maximum(0., w[12, 2] - w[5, 0])])
    return win, cross, _vza_gate(lat, lon) * psi


def effective_lat(lat, lat_floor=LAT_FLOOR):
    return np.maximum(np.abs(lat), lat_floor)


@dataclass
class Summary:
    groups: dict[str, np.ndarray]  # (recent, latest, trend) × dim
    sequence: dict[str, np.ndarray]
    weights: np.ndarray
    latitude: float

    def physics(self):
        z = np.zeros(12)
        for s in (1, 0):
            eye = self.groups["eye"][s].reshape(8, 8, 5)
            wall = self.groups["wall"][s].reshape(8, 10, 5)
            z[:7] += eye[[0, 1, 2, 3, 4, 5, 7], :3, 4].sum(axis=1, dtype=float) / 6
            # latest 在原始 NumPy 训练端按 float32 做六项归约。
            t = wall[:4, 1:4, :2].reshape(4, 6).astype(np.float32 if s == 1 else float)
            z[7:11] += t.mean(axis=1).astype(float) * 0.5
        z[11] = (z[3] - 230) * (210 - z[10])
        return z


def summarize_features(feat, lat):
    valid = np.isfinite(feat.groups["eye"]).any(axis=1)
    if np.any(valid & ~np.isfinite(feat.minutes)):
        raise ValueError("眼区有效帧缺少时间")
    if not valid.any():
        raise ValueError("至少需要一帧带时间且眼区有效的扫描")
    lag = np.where(valid, feat.minutes - feat.minutes[valid].max(), -np.inf)
    recent_w = np.exp(lag / 45.)
    seq = np.exp(lag / 180.)
    weights = (seq / seq.sum()).astype(np.float32).astype(float)
    groups = {}
    for g in GROUP_NAMES:
        x = feat.groups[g].astype(float)
        mask = valid[:, None] & np.isfinite(x)
        mass = np.where(mask, recent_w[:, None], 0.)
        past = mask & (lag[:, None] <= -60.)
        with np.errstate(invalid="ignore"):
            recent = (np.where(mask, x, 0.) * mass).sum(axis=0) / mass.sum(axis=0)
            trend = recent - np.where(past, x, 0.).sum(axis=0) / past.sum(axis=0)
        index = np.where(mask, lag[:, None], -np.inf).argmax(axis=0)
        latest = np.where(mask.any(axis=0), x[index, np.arange(x.shape[1])], np.nan)
        groups[g] = np.stack((recent, latest, trend))
    return Summary(groups, {g: feat.groups[g] for g in SEQ_GROUPS}, weights, float(lat))


def _standardize(x, mean, scale):
    return np.where(np.isfinite(x), np.clip((x - mean) / scale, -5., 5.), 0.)


def _spline(x, width):
    phi = x[..., None] - KNOTS
    phi /= width
    np.square(phi, out=phi)
    phi *= -0.5
    np.exp(phi, out=phi)
    phi /= np.linalg.norm(phi, axis=-1, keepdims=True)
    return phi


@dataclass
class Normalizer:
    cols: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def apply(self, x):
        return _standardize(x[..., self.cols], self.mean, self.scale)


@dataclass
class Stat:
    norm: Normalizer
    matern_mass: float
    linear: np.ndarray
    support: np.ndarray
    spline: tuple

    def predict(self, values, dual):
        x = self.norm.apply(values)
        result = x @ self.linear
        for width, coeff in zip(SPLINE_WIDTHS, self.spline):
            result += np.einsum("ij,ij->", _spline(x, width), coeff)
        diff = self.support - x
        r = np.sqrt(3 * np.einsum("ij,ij->i", diff, diff) / len(x) + 1e-12)
        return result + self.matern_mass * (((1 + r) * np.exp(-r)) @ dual)


@dataclass
class Sequence:
    norm: Normalizer
    mass: np.ndarray
    weights: np.ndarray
    support: np.ndarray
    scale: np.ndarray

    def predict(self, values, weights, dual):
        x = self.norm.apply(values).astype(np.float32).astype(float)
        dim = x.shape[1]
        # 展平支持帧，用内积恒等式避免分配 (6,n,6,dim) 广播数组。
        z = self.support.reshape(-1, dim).astype(float)
        d = -2 * (x @ z.T)
        d += np.einsum("ij,ij->i", x, x)[:, None]
        d += np.einsum("ij,ij->i", z, z)
        d = np.maximum(d, 0., out=d).reshape(FRAMES, -1, FRAMES) / dim
        ds = ((x[:, None] - x[None, :]) ** 2).mean(axis=2)
        widths = 2 * np.asarray(SEQ_WIDTHS)
        self_gram = np.einsum("i,ijk,j->k", weights, np.exp(-ds[..., None] / widths), weights)
        inv_norm = 1 / np.sqrt(self_gram.clip(1e-6))
        gram = np.einsum("i,injk,nj->nk", weights, np.exp(-d[..., None] / widths), self.weights)
        return np.einsum("n,nk,nk,k->", dual, gram, self.scale, self.mass * inv_norm)


@dataclass
class Model:
    format: str
    intercept: float
    dual: np.ndarray
    summaries: dict
    sequences: dict
    flags: int = 0
    lat_mean: float = 0.
    lat_scale: float = 1.
    lat_weight: float = 0.
    lat_mass: float = 0.
    latitude: np.ndarray | None = None
    ahi_mean: np.ndarray | None = None
    ahi_scale: np.ndarray | None = None
    ahi_weight: np.ndarray | None = None
    slope: float = 1.
    offset: float = 0.
    lat_floor: float = 0.
    b13_blocks = ()

    def predict(self, summary, lon=None, b5_quantiles=None, b13_diags=None):
        """四通道基础项。扩展模型可通过 super().predict(summary) 复用。"""
        result = self.intercept
        for g in GROUP_NAMES:
            for s, stat in enumerate(self.summaries[g]):
                if stat is not None:
                    result += stat.predict(summary.groups[g][s], self.dual)
            if g in self.sequences:
                result += self.sequences[g].predict(summary.sequence[g], summary.weights, self.dual)
        if self.flags & (FLAG_LAT_LIN | FLAG_LAT_M32):
            lat_val = effective_lat(summary.latitude, self.lat_floor)
            z = np.clip((lat_val - self.lat_mean) / self.lat_scale, -5., 5.)
            if self.flags & FLAG_LAT_LIN:
                result += self.lat_weight * z
            if self.flags & FLAG_LAT_M32:
                r = np.sqrt(3 * (z - self.latitude) ** 2 + 1e-12)
                result += self.lat_mass * (((1 + r) * np.exp(-r)) @ self.dual)
        if self.flags & FLAG_AHI:
            result += self.ahi_weight @ _standardize(summary.physics(), self.ahi_mean, self.ahi_scale)
        if not math.isfinite(result):
            raise ValueError("模型输出 dP 非有限值")
        return float(result)


@dataclass
class B13Model(Model):
    b13_blocks: tuple = ()

    def predict(self, summary, lon=None, b5_quantiles=None, b13_diags=None):
        if lon is None or b5_quantiles is None or b13_diags is None:
            raise ValueError("B13 模型需要经度、五波段分位数和眼区诊断")
        blocks = extract_b13_blocks_single(summary.latitude, lon, b5_quantiles, b13_diags,
                                           len(self.b13_blocks))
        result = super().predict(summary)
        for stat, values in zip(self.b13_blocks, blocks):
            if stat is not None:
                result += stat.predict(values, self.dual)
        if not math.isfinite(result):
            raise ValueError("模型输出 dP 非有限值")
        return float(result)


class _Reader:
    def __init__(self, stream, mapped=False):
        self.stream = stream
        self.data = np.memmap(stream.name, mode="r", dtype="u1") if mapped else None

    def check(self, ok, reason):
        if not ok:
            raise ValueError(f"{self.stream.name} @ {self.stream.tell()} — {reason}")

    def array(self, shape, dtype="<f8"):
        size = shape if isinstance(shape, int) else math.prod(shape)
        if self.data is None:
            a = np.fromfile(self.stream, dtype=dtype, count=size)
        else:
            pos = self.stream.tell()
            end = pos + size * np.dtype(dtype).itemsize
            self.check(end <= self.data.size, "权重文件被截断")
            a = np.frombuffer(self.data, dtype=dtype, count=size, offset=pos)
            self.stream.seek(end)
        self.check(a.size == size, "权重文件被截断")
        self.check(np.isfinite(a).all(), "存在非有限系数")
        return a.reshape(shape)

    def uint(self):
        return int(self.array(1, "<u4")[0])

    def normalizer(self, dim):
        size = self.uint()
        self.check(size <= dim, "归一化维数越界")
        cols = self.array(size, "<u4")
        mean, scale = self.array(size), self.array(size)
        self.check(not size or (cols[-1] < dim and np.all(cols[1:] > cols[:-1])), "列号越界或非严格递增")
        self.check(np.all(scale > 0), "归一化尺度必须为正")
        return Normalizer(cols, mean, scale)

    def stat(self, dim, n, spline):
        norm = self.normalizer(dim)
        size = len(norm.cols)
        if not size:
            return None
        mass = float(self.array(1)[0])
        self.check(mass >= 0, "Matérn 质量为负")
        linear = self.array(size)
        support = self.array((n, size))
        coeff = tuple(self.array((size, len(KNOTS))) for _ in SPLINE_WIDTHS) if spline else ()
        return Stat(norm, mass, linear, support, coeff)

    def sequence(self, dim, n):
        norm = self.normalizer(dim)
        self.check(len(norm.cols) > 0, "缺少序列列号")
        mass = self.array(len(SEQ_WIDTHS))
        w = self.array((n, FRAMES))
        support = self.array((n, FRAMES, len(norm.cols)), "<f4")
        scale = self.array((n, len(SEQ_WIDTHS)))
        self.check(np.all(mass >= 0) and np.all((w >= 0) & (w <= 1)) and np.all(scale > 0),
                   "序列核权重或尺度无效")
        return Sequence(norm, mass, w, support, scale)

    def extension(self, model, n):
        model.flags = flags = self.uint()
        self.check(flags <= 63, "未知 MOD2 标志位")
        if flags & (FLAG_LAT_LIN | FLAG_LAT_M32):
            model.lat_mean, model.lat_scale, model.lat_weight, model.lat_mass = self.array(4)
            self.check(model.lat_scale > 0 and model.lat_mass >= 0, "纬度核参数无效")
            model.latitude = self.array(n)
        if flags & FLAG_AHI:
            self.check(self.uint() == 12, "AHI 维数错误")
            model.ahi_mean, model.ahi_scale, model.ahi_weight = self.array((3, 12))
            self.check(np.all(model.ahi_scale > 0), "AHI 尺度必须为正")
        if flags & FLAG_LOO:
            model.slope, model.offset = self.array(2)
            self.check(model.slope > 0, "LOO 斜率必须为正")
        if flags & FLAG_LAT_BOUNDED:
            self.check(flags & (FLAG_LAT_LIN | FLAG_LAT_M32), "有界纬度标志缺少纬度核")
            model.lat_floor = float(self.array(1)[0])
            self.check(0. <= model.lat_floor <= 90., "纬度下限越界")
        if flags & FLAG_B13_EXT:
            count = self.uint()
            self.check(1 <= count <= len(B13_BLOCKS), "B13 块数越界")
            blocks = []
            for name, dim in B13_BLOCKS[:count]:
                self.check(self.uint() == dim, f"B13 块 {name} 维数错误")
                blocks.append(self.stat(dim, n, False))
            model = B13Model(**vars(model), b13_blocks=tuple(blocks))
        if not flags & FLAG_LAT_LIN:
            self.check(model.lat_weight == 0., "未启用线性纬度核时权重必须为零")
        return model


def read_v1m_flags(path):
    """只定位标志位，跳过变长的归一化、系数和支持数组。完整校验由 load_model 负责。"""
    with Path(path).open("rb") as stream:
        magic = stream.read(8)
        if magic == b"H9V1MOD1":
            return 0
        src = _Reader(stream)
        src.check(magic == b"H9V1MOD2", "未知模型格式")
        n = src.uint()
        src.check(1 <= n <= 4096, "支持样本数越界")
        stream.seek(8 * (1 + n), 1)
        for i, (g, dim) in enumerate(zip(GROUP_NAMES, GROUP_DIMS)):
            for s in range(3):
                size = src.uint()
                src.check(size <= dim, "归一化维数越界")
                if size:
                    spline = len(KNOTS) * len(SPLINE_WIDTHS) if i <= 2 and s == 0 else 0
                    stream.seek(20 * size + 8 * (1 + size * (1 + n + spline)), 1)
            if g in SEQ_GROUPS:
                size = src.uint()
                src.check(0 < size <= dim, "序列维数越界")
                widths = len(SEQ_WIDTHS)
                stream.seek(20 * size + 8 * (widths + n * (FRAMES + widths))
                            + 4 * n * FRAMES * size, 1)
        flags = src.uint()
        src.check(flags <= 63, "未知 MOD2 标志位")
        return flags


def load_model(path, *, mapped=False):
    """mapped=True 时以只读映射承载系数，用于同时反解五折。"""
    with Path(path).open("rb") as stream:
        magic = stream.read(8)
        src = _Reader(stream, mapped)
        src.check(magic in (b"H9V1MOD1", b"H9V1MOD2"), "未知模型格式")
        n = src.uint()
        src.check(1 <= n <= 4096, "支持样本数越界")
        model = Model(magic.decode("ascii"), float(src.array(1)[0]), src.array(n), {}, {})
        for i, (g, dim) in enumerate(zip(GROUP_NAMES, GROUP_DIMS)):
            model.summaries[g] = [src.stat(dim, n, i <= 2 and s == 0) for s in range(3)]
            if g in SEQ_GROUPS:
                model.sequences[g] = src.sequence(dim, n)
        if magic == b"H9V1MOD2":
            model = src.extension(model, n)
        src.check(not stream.read(1), "模型尾部有多余字节")
        return model


def _model(item):
    return item if isinstance(item, Model) else load_model(item)


def eval_summary_records(models, records):
    """对 (fold, Summary) 序列按折推理，以输入顺序返回 OOF dP。"""
    models = list(models)
    by_fold = [[] for _ in models]
    for i, (fold, summary) in enumerate(records):
        if not 0 <= fold < len(models):
            raise ValueError("折号越界")
        by_fold[fold].append((i, summary))
    result = np.empty(sum(map(len, by_fold)))
    for item, rows in zip(models, by_fold):
        if rows:
            model = _model(item)
            for i, summary in rows:
                result[i] = model.predict(summary)
            del model
    return result


def predict_ensemble(feat, diag_latest, lat, lon=None, models=(), center_mode="geo",
                     b5_quantiles=None, b13_diags=None):
    """models 可为路径或已加载的 Model。字段对齐 h9dp_geo_cli --json。"""
    if center_mode not in ("geo", "orig") or not (abs(lat) <= 90 and (lon is None or abs(lon) <= 360)):
        raise ValueError("定心模式或经纬度无效")
    summary = summarize_features(feat, lat)
    folds = []
    tail = 0.
    signature = None
    for item in models:
        model = _model(item)
        current = (model.format, model.flags, len(model.b13_blocks))
        if signature is not None and current != signature:
            raise ValueError("不能混用不同版本的模型")
        signature = current
        pred = model.predict(summary, lon, b5_quantiles, b13_diags)
        folds.append(pred)
        tail += model.slope * pred + model.offset
        del model
    if not folds:
        raise ValueError("至少需要一个模型")
    d = diag_latest
    result = dict(dp_mean=float(np.mean(folds)), dp_std=float(np.std(folds, ddof=1)) if len(folds) > 1 else 0.,
                  center_mode=center_mode, dp_tail_debiased=float(tail / len(folds)), model_format=signature[0],
                  vza_deg=vza_deg(lat, lon) if lon is not None else None, lat=float(lat),
                  lon=float(lon) if lon is not None else None, wc_x=float(d.wc_x),
                  wc_y=float(d.wc_y), wc_offset_km=float(d.offset_km), fence_radius_px=float(d.fence_radius_px),
                  sealed_anchor=bool(d.sealed_anchor))
    frame = int(np.nanargmax(feat.minutes))
    for key, group, plane, origin in (
        ("ahi_eye_b08_p97_c", "eye", 0, 273.15),
        ("ahi_eye_b09_p97_c", "eye", 1, 273.15),
        ("ahi_eye_b10_p97_c", "eye", 2, 273.15),
        ("ahi_eye_b16_p97_c", "eye", 3, 273.15),
        ("ahi_wall_b16_p03_c", "wall", 3, 273.15),
        ("ahi_relief_b08_p97_k", "relief", 0, 0.),
        ("ahi_relief_b09_p97_k", "relief", 1, 0.),
        ("ahi_relief_b10_p97_k", "relief", 2, 0.),
        ("ahi_relief_b16_p97_k", "relief", 3, 0.),
        ("ahi_eye_b09_b08_p97_k", "eye", 4, 0.),
        ("ahi_relief_b09_b08_p97_k", "relief", 4, 0.),
    ):
        value = latest_ring_mean(feat, frame, group, plane) - origin
        result[key] = value if math.isfinite(value) else None
    result["folds"] = folds
    return result
