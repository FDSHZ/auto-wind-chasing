"""导入或下载 Gen-2 五折权重，兼容 V1 下载和本地纬度模型派生。"""

import csv
import hashlib
from http.client import HTTPException
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request

import numpy as np

from .wc_features import FRAMES, GROUP_DIMS, GROUP_NAMES
from .wc_model import (B13_FLAGS, BOUNDED_LAT_FLAGS, LAT_FLOOR, SEQ_GROUPS, SEQ_WIDTHS, SPLINE_WIDTHS,
                       STAT_NAMES, _spline, effective_lat, load_model)


DEFAULT_MODEL = "m2"
MODEL_PREFIXES = {"m2": "m2_", "m3": "m3_", "lat": "phase1a_lat_", "v1": ""}
BLOCK_COUNTS = {"m2": 2, "m3": 3}
SOURCE_PREFIXES = {"m2": ("gen2_s4b_orig_lat_", "gen2_s4b_m2_lat_"), "m3": ("gen2_s4b_m3_lat_",)}
SIBLING_MODELS = Path(__file__).resolve().parents[2] / "H9dP静轨暖心试水" / "models"
RELEASE_URL = "https://github.com/FDSHZ/auto-wind-chasing/releases/download/weights-v2"
# weights-v2 发布文件与封存版本 804c71b 一致，镜像下载也校验断点拼接后的完整内容。
EXPECTED_V2_SHA256 = {
    "m2_fold0.v1m": (40858108, "cf19f57dec6aace51cb58c49cb73f21a9782142f53a0af6099dad1f65886f046"),
    "m2_fold1.v1m": (40782956, "31da7462cdadfcfb04c369cecbdd85f0b5ea04a2b82581758c4b3e53586c666e"),
    "m2_fold2.v1m": (40858108, "d2e3ce19846e55d8f50b547b703a674c37c3971a55d37d9d8b1c631a2ec553b3"),
    "m2_fold3.v1m": (40782956, "234f2236b5b98c4b31eec816f490d5763a6a4678e17a3aca889b8b1ad3d84a96"),
    "m2_fold4.v1m": (40782956, "4526cb7183ef6eda05b2fa2308385019c0895d139b4c5cec63a845dbc9f1dd87"),
    "m3_fold0.v1m": (40927564, "c1e9966dbe04927a79b87a9f08212254fbb398b7d8a0a877dfa0ba3751c023a4"),
    "m3_fold1.v1m": (40852284, "5030c5d05ebd200b32bcf05b3016067c7d63bed4a2dd9d5256bc4ce86008d46e"),
    "m3_fold2.v1m": (40927564, "6960b61e9939d97adb546e29045b304f505ee099b70bbc5a3291317a5aaf5be5"),
    "m3_fold3.v1m": (40852284, "24dc85bd833e69e27673511891a6ffe635c8092231f58c98318720f1b498b33d"),
    "m3_fold4.v1m": (40852284, "829e88b4ae7dfab6677af20c7a8b7add0a580acf6608e75337d16bff4595d476"),
}
WEIGHTS_DIR = Path(__file__).resolve().parent / "权重"
META_PATH = Path(__file__).resolve().with_name("motis_546_meta.csv")
EXPECTED_V1_SHA256 = {
    "fold0.v1m": (32009844, "dbe45fea405292265bc968297458d2f290fa98f6f97d89c736566a494222afa4"),
    "fold1.v1m": (32082476, "c4b03037e5b6cae3eb2ba43aafe4b02106ef846e5a65d99ebb468fa66307104a"),
    "fold2.v1m": (32082476, "269180964c008fc0fd647ce1429cd7486dc563c3f84db72ec5a7bd4a32ad75ae"),
    "fold3.v1m": (32082476, "bbb270a16bdf717f745e50660f33b97fbdd901d62a8a9724c4d77c6e43e47dc8"),
    "fold4.v1m": (32082476, "83a4d50425fbea1db2c1849aa2749ca68fc16f4d6164964af3df2cfa6c28f10d"),
}


def _paths(model_set, weights_dir):
    if model_set not in MODEL_PREFIXES:
        raise ValueError(f"模型集仅支持 {', '.join(MODEL_PREFIXES)}")
    return [Path(weights_dir) / f"{MODEL_PREFIXES[model_set]}fold{k}.v1m" for k in range(5)]


def select_models(model_set=None, weights_dir=WEIGHTS_DIR):
    """只查找指定模型集，绝不在推理时下载、重训或切换模型。"""
    paths = _paths(DEFAULT_MODEL if model_set is None else model_set, weights_dir)
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{weights_dir} 缺少 {', '.join(missing)}，请先运行 --init-weights")
    return paths


def _verified(path, expected):
    size, digest = expected
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest() == digest


def _download(url, part, expected):
    size = expected[0]
    start = part.stat().st_size if part.is_file() else 0
    if start >= size:
        if _verified(part, expected):
            return
        part.unlink()
        start = 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=45) as response:
        if response.status == 206:
            value = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
            if not match or int(match[1]) != start or int(match[3]) != size or not start <= int(match[2]) < size:
                raise OSError(f"Range 响应与请求不符 {value!r}")
        elif response.status == 200:
            start = 0  # 服务端忽略 Range，改为从头写入
        else:
            raise OSError(f"HTTP {response.status}")
        with part.open("ab" if start else "wb") as f:
            while buf := response.read(512 * 1024):
                if f.tell() + len(buf) > size:
                    raise OSError("下载数据超过预期文件大小")
                f.write(buf)
    if part.stat().st_size < size:
        raise OSError("传输提前结束，将断点续传")
    if not _verified(part, expected):
        part.unlink()
        raise OSError("SHA-256 校验失败")


def fetch_v1_weights(weights_dir=WEIGHTS_DIR, *, bases=None, progress=print):
    directory = Path(weights_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if bases is None:
        bases = (os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "https://hf-mirror.com")
    sources = list(dict.fromkeys(base.rstrip("/") for base in bases))
    if not sources:
        raise ValueError("未指定权重来源")
    paths = []
    for name, expected in EXPECTED_V1_SHA256.items():
        dest = directory / name
        paths.append(dest)
        if _verified(dest, expected):
            continue
        part = dest.with_suffix(".v1m.part")
        for base in sources:
            url = f"{base}/username131072/H9dP-V1/resolve/main/{name}"
            for attempt in range(1, 5):
                if progress:
                    progress(f"下载 {name} ({base}, {attempt}/4)")
                try:
                    _download(url, part, expected)
                except (OSError, HTTPException) as exc:
                    last_error = exc
                    if progress:
                        progress(str(exc))
                    continue
                os.replace(part, dest)
                break
            else:
                continue
            break
        else:
            raise OSError(f"{name} 所有下载源均失败，{last_error}") from last_error
    return paths


def _metadata(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 546:
        raise ValueError("MOTIS 元数据必须包含 546 条记录")
    y = np.array([float(row["dP"]) for row in rows])
    lat = np.array([float(row["lat"]) for row in rows])
    q = np.array([("Good", "Fair", "Poor").index(row["quality"]) for row in rows])
    keys = np.array([row["storm_key"] for row in rows])
    if not np.isfinite(y).all() or not np.all(np.abs(lat) <= 90) or np.any(keys == ""):
        raise ValueError("MOTIS 气压差、纬度或台风标识无效")
    return y, lat, q, keys


def record_folds(size=546, folds=5, seed=1):
    assignment = np.empty(size, dtype=int)
    assignment[np.random.default_rng(seed).permutation(size)] = np.arange(size) % folds
    return assignment


def _recover_columns(states, assignment, start, end):
    """以列分块控制峰值内存。每个样本在四个训练集中出现。"""
    shape = (len(assignment), end - start)
    value = np.full(shape, np.nan)
    seen, zeros, clips = np.zeros((3, *shape), dtype=np.int8)
    means = np.full((5, shape[1]), np.nan)
    for k, state in enumerate(states):
        if state is None:
            continue
        norm = state.norm
        left, right = np.searchsorted(norm.cols, [start, end])
        if left == right:
            continue
        sl = slice(left, right)
        cols = norm.cols[sl].astype(int) - start
        mu = norm.mean[sl]
        means[k, cols] = mu
        ix = np.ix_(assignment != k, cols)
        x = state.support.reshape(-1, len(norm.cols))[:, sl]
        clipped = np.abs(x) == 5
        prev = value[ix]
        inv = mu + norm.scale[sl] * x
        # 优先取未截断值。全部截断时保留同方向最紧的界。
        bound = np.where(x > 0, np.fmax(prev, inv), np.fmin(prev, inv))
        value[ix] = np.where(clipped, np.where(seen[ix] == clips[ix], bound, prev), inv)
        seen[ix] += 1
        zeros[ix] += x == 0
        clips[ix] += clipped

    missing = zeros == seen
    value[missing] = np.nan
    always = (clips == seen) & ~missing
    sums = np.array([means[k] * np.isfinite(value[assignment != k]).sum(axis=0) for k in range(5)])
    # 训练集总和相加为全量总和的四倍。留出块只有一个未知量时可解。
    for k in range(5):
        idx = np.flatnonzero(assignment == k)
        mask = always[idx]
        cols = np.flatnonzero((mask.sum(axis=0) == 1) & np.isfinite(sums).all(axis=0))
        if not cols.size:
            continue
        ix = idx[mask[:, cols].argmax(axis=0)], cols
        delta = sums.sum(axis=0) / 4 - sums[k] - np.nansum(value[idx], axis=0)
        estimate = value[ix] + delta[cols]
        outward = (estimate - value[ix]) * (value[ix] - means.mean(axis=0)[cols]) >= 0
        value[ix] = np.where(outward, estimate, value[ix])
    return value


def recover(models, folds):
    """重建 Summary 的 18 组统计量、两组序列和 FP32 帧权重。"""
    weights = np.zeros((len(folds), FRAMES))
    for k, model in enumerate(models):
        weights[folds != k] = model.sequences["waves"].weights
    for k, model in enumerate(models):
        for seq in model.sequences.values():
            if not np.array_equal(weights[folds != k], seq.weights):
                raise ValueError(f"第 {k} 折序列权重不一致")
    raw = {"seq_weights": weights, "fold": folds}
    for g, dim in zip(GROUP_NAMES, GROUP_DIMS):
        stats = (*STAT_NAMES, "seq") if g in SEQ_GROUPS else STAT_NAMES
        for s, stat in enumerate(stats):
            seq = stat == "seq"
            states = [m.sequences[g] if seq else m.summaries[g][s] for m in models]
            assignment = folds.repeat(FRAMES) if seq else folds
            dtype = np.float32 if seq or stat == "latest" else float
            value = np.empty((len(assignment), dim), dtype=dtype)
            for start in range(0, dim, 64):
                end = min(start + 64, dim)
                value[:, start:end] = _recover_columns(states, assignment, start, end)
            if seq:
                value = value.reshape(len(folds), FRAMES, dim)
                value[weights == 0] = np.nan
            raw[f"{g}_{stat}"] = value
    return raw


def _recover_base(paths, y):
    models = []
    folds = record_folds()
    for k, path in enumerate(paths):
        if not _verified(path, EXPECTED_V1_SHA256[path.name]):
            raise ValueError(f"{path} 大小或 SHA-256 校验失败")
        model = load_model(path, mapped=True)
        train = y[folds != k]
        if (model.format != "H9V1MOD1" or len(model.dual) != len(train)
                or not abs(model.intercept - 8 * model.dual.sum() - train.mean()) < 1e-9):
            raise ValueError(f"{path} 与 MOTIS 元数据或原始分折不匹配")
        models.append(model)
    return recover(models, folds)


def storm_split(keys, y):
    """Storm-Group5Fold，按风暴整体分配，平衡样本数、强台数及一二阶矩。"""
    names, idx = np.unique(keys, return_inverse=True)
    z = (y - y.mean()) / y.std()
    fields = np.column_stack((np.ones(len(y)), y >= 100, z, z*z))
    totals = np.array([fields[idx == j].sum(axis=0) for j in range(len(names))])
    target = fields.sum(axis=0) / 5
    scale = np.array([1, .6, 3, 5])
    vectors = totals / scale
    rng = np.random.default_rng(546)
    best = np.inf
    # 每折增加一个零向量，与其交换等价于单独移动一场风暴。
    vec = np.vstack((vectors, np.zeros((5, 4))))
    i, j = np.triu_indices(len(vec), 1)
    i, j = i[i < len(names)], j[i < len(names)]
    delta = vec[j] - vec[i]
    sq = (delta**2).sum(axis=1)
    for _ in range(20):
        residual = np.tile(-target / scale, (5, 1))
        a = np.empty(len(vec), dtype=int)
        a[len(names):] = np.arange(5)
        order = np.argsort(-np.linalg.norm(vectors, axis=1) * rng.uniform(.7, 1.3, len(names)))
        for u in order:
            a[u] = (residual @ vectors[u]).argmin()
            residual[a[u]] += vectors[u]
        while True:
            gain = sq + np.einsum("ij,ij->i", delta, residual[a[i]] - residual[a[j]])
            p = gain.argmin()
            if gain[p] > -1e-10:
                break
            u, v = i[p], j[p]
            residual[a[u]] += delta[p]
            residual[a[v]] -= delta[p]
            a[u], a[v] = a[v], a[u]
            a[len(names):] = np.arange(5)
        score = (residual**2).sum()
        if score < best:
            best, split = score, a[idx]
    return split


def _normalized(values, tr):
    train = values[tr].reshape(-1, values.shape[-1])
    finite = np.isfinite(train)
    count = finite.sum(axis=0)
    keep = count >= max(3, math.ceil(len(train) * .15))
    train, finite, count = train[:, keep], finite[:, keep], count[keep]
    # latest / seq 的原始均值求和保留 float32，再由除法提升为 double。
    mean = np.where(finite, train, 0).sum(axis=0) / count
    if not keep.any():
        raise ValueError("训练数据没有可用的特征列")
    residual = train - mean
    residual[~finite] = 0.
    del train, finite
    scale = np.sqrt((residual**2).sum(axis=0) / count).clip(.05)
    residual /= scale
    np.clip(residual, -5., 5., out=residual)
    return np.flatnonzero(keep), mean, scale, residual


def _temporal_blocks(x, weights):
    n = len(weights)
    w = weights.astype("f")
    dist = x @ x.T
    dist /= x.shape[1]
    norms = dist.diagonal().copy()
    dist *= -2
    for i in range(0, len(dist), 128):
        dist[i:i+128] += norms[i:i+128, None] + norms
    np.maximum(dist, 0, out=dist)
    dist = dist.reshape(n, FRAMES, n, FRAMES)
    for width in SEQ_WIDTHS:
        gram = np.empty((n, n), dtype="f")
        for i in range(0, n, 32):
            sl = slice(i, i + 32)
            gram[sl] = np.einsum("ia,iajb,jb->ij", w[sl], np.exp(-dist[sl] / (2 * width)), w)
        scale = 1 / np.sqrt(gram.diagonal().clip(1e-6))
        yield gram * scale[:, None] * scale[None]


def _fold_blocks(raw, tr):
    blocks = np.empty((49, len(tr), len(tr)))
    priors = []

    def add(gram, weight):
        blocks[len(priors)] = gram
        priors.append(np.log(weight))

    def spatial(values, weight, spline=False):
        x = _normalized(values, tr)[-1]
        dim = x.shape[1]
        dot = x @ x.T / dim
        add(dot, weight)
        d = np.maximum(0, dot.diagonal()[:, None] + dot.diagonal() - 2 * dot)
        r = np.sqrt(3 * d + 1e-12)
        add((1 + r) * np.exp(-r), weight)
        if spline:
            for width in SPLINE_WIDTHS:
                phi = _spline(x, width).reshape(len(tr), -1)
                add(phi @ phi.T / dim, .035)

    for g in GROUP_NAMES:
        for stat in STAT_NAMES:
            recent = stat == "recent"
            spatial(raw[f"{g}_{stat}"], .065 if recent else .035, recent and g in GROUP_NAMES[:3])
        if g in SEQ_GROUPS:
            z = _normalized(raw[g + "_seq"], tr)[-1].astype("f")
            for gram in _temporal_blocks(z, raw["seq_weights"][tr]):
                add(gram, .12)
            del z
    z = _normalized(raw["eff_lat"], tr)[-1]
    r = np.sqrt(3 * (z - z.T)**2 + 1e-12)
    add((1 + r) * np.exp(-r), .065)
    if len(priors) != len(blocks):
        raise RuntimeError("纬度模型需要 49 个核块")
    return blocks, np.array(priors)


def _covariance(theta, blocks, q):
    cov = (np.exp(theta[:-3]) @ blocks.reshape(len(blocks), -1)).reshape(len(q), -1)
    cov += 8.
    cov.flat[::len(q)+1] += np.exp(theta[-3:])[q] + .002
    return cov


def _gradient(theta, blocks, target, q, w, prior):
    """加权 LOO、边际似然与先验正则项对 log 参数的解析梯度。"""
    n = len(target)
    inv = np.linalg.inv(_covariance(theta, blocks, q))
    dual = inv @ target
    diag = inv.diagonal()
    loo = dual / diag
    adj = 2 * w * loo / (diag * n)
    grad = (inv * (adj * loo)) @ inv - np.outer(inv @ adj, dual)
    grad += (.12 / n) * (inv - np.outer(dual, dual))
    gm = (blocks.reshape(len(blocks), -1) @ grad.ravel()) * np.exp(theta[:-3])
    gn = np.bincount(q, weights=grad.diagonal(), minlength=3) * np.exp(theta[-3:])
    return np.r_[gm + .006 * (theta[:-3] - prior) / len(prior), gn]


def _gp(blocks, prior, y, q):
    target = (y - y.mean()) / y.std()
    w = np.array([1., .38, .22])[q]
    w /= w.mean()
    theta = np.r_[prior, -2.8, -1.9, -1.4]
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    for t in range(1, 111):
        grad = _gradient(theta, blocks, target, q, w, prior)
        m = .9 * m + .1 * grad
        v = .999 * v + .001 * grad**2
        theta -= .045 * (m / (1 - .9**t)) / (np.sqrt(v / (1 - .999**t)) + 1e-8)
    inv = np.linalg.inv(_covariance(theta, blocks, q))
    dual = inv @ target
    loo = y - y.std() * dual / inv.diagonal()
    slope = y.std() / loo.std()
    return np.exp(theta[:-3]), dual * y.std(), (slope, y.mean() - slope * loo.mean())


def _sequence_scales(z, weights):
    # 导出时从已截断为 FP32 的支持向量按双精度重新计算自归一化。
    rows = z.reshape(len(weights), FRAMES, -1).astype(float)
    dot = rows @ rows.transpose(0, 2, 1) / rows.shape[-1]
    norms = dot.diagonal(axis1=1, axis2=2)
    ds = np.maximum(norms[:, :, None] + norms[:, None, :] - 2 * dot, 0)
    return np.column_stack([
        np.einsum("ia,iab,ib->i", weights, np.exp(-ds / (2 * width)), weights).clip(1e-6)**-.5
        for width in SEQ_WIDTHS])


def _write_lat(out, raw, tr, y, mass, dual, sd):
    def write(a, dtype="<f8"):
        out.write(np.ascontiguousarray(a, dtype=dtype).tobytes())

    def normalized(name):
        cols, mean, scale, z = _normalized(raw[name], tr)
        write(len(cols), "<u4")
        write(cols, "<u4")
        write(mean)
        write(scale)
        return z

    out.write(b"H9V1MOD2")
    write(len(tr), "<u4")
    write(y.mean() + 8 * dual.sum())
    write(dual)
    masses = iter(mass)
    for g in GROUP_NAMES:
        for stat in STAT_NAMES:
            z = normalized(f"{g}_{stat}")
            size = z.shape[1]
            lin, matern = next(masses), next(masses)
            write(matern)
            write((dual @ z) * (lin / size))
            write(z)
            if g in GROUP_NAMES[:3] and stat == "recent":
                for width in SPLINE_WIDTHS:
                    phi = _spline(z, width)
                    write(np.einsum("i,ijk->jk", dual, phi) * (next(masses) / size))
                    del phi
        if g in SEQ_GROUPS:
            z = normalized(g + "_seq").astype("<f4")
            weights = raw["seq_weights"][tr].astype("f").astype(float)
            write([next(masses) for _ in SEQ_WIDTHS])
            write(weights)
            write(z, "<f4")
            write(_sequence_scales(z, weights))

    write(BOUNDED_LAT_FLAGS, "<u4")
    _, mean, scale, z = _normalized(raw["eff_lat"], tr)
    write(mean)
    write(scale)
    write(0.)
    write(next(masses))
    write(z)
    write(sd)
    write(LAT_FLOOR)
    if next(masses, None) is not None:
        raise RuntimeError("核块数量与导出布局不一致")


def is_bounded_lat(model):
    return (model.format == "H9V1MOD2" and model.flags == BOUNDED_LAT_FLAGS
            and model.lat_weight == 0. and model.lat_floor == LAT_FLOOR)


def _valid_lat(path, n=None):
    if not path.is_file():
        return False
    try:
        model = load_model(path, mapped=True)
    except ValueError:
        return False
    return is_bounded_lat(model) and (n is None or len(model.dual) == n)


def derive_lat_weights(weights_dir=WEIGHTS_DIR, *, meta_path=META_PATH, force=False):
    """从校验过的五折基础模型派生纬度模型，五折均通过回读后再逐文件发布。"""
    directory = Path(weights_dir)
    paths = _paths("lat", directory)
    if not force and all(_valid_lat(p) for p in paths):
        return paths
    sources = select_models("v1", directory)
    y, lat, q, keys = _metadata(meta_path)
    raw = _recover_base(sources, y)
    raw["eff_lat"] = effective_lat(lat, LAT_FLOOR)[:, None]
    folds = storm_split(keys, y)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".lat-") as tmp:
        for k, dest in enumerate(paths):
            tr = np.flatnonzero(folds != k)
            blocks, prior = _fold_blocks(raw, tr)
            posterior = _gp(blocks, prior, y[tr], q[tr])
            del blocks
            staged = Path(tmp) / dest.name
            with staged.open("wb") as out:
                _write_lat(out, raw, tr, y[tr], *posterior)
            if not _valid_lat(staged, len(tr)):
                raise ValueError(f"派生模型回读校验失败 {dest.name}")
            del posterior
        for dest in paths:
            os.replace(Path(tmp) / dest.name, dest)
    return paths


def check_gen2(model, model_set):
    count = BLOCK_COUNTS[model_set]
    if model.format != "H9V1MOD2" or model.flags != B13_FLAGS or len(model.b13_blocks) != count:
        raise ValueError(f"{model_set} 需要 H9V1MOD2 flags={B13_FLAGS} 和 {count} 个 B13 块")


def _valid_gen2(path, model_set):
    try:
        check_gen2(load_model(path, mapped=True), model_set)
    except (OSError, ValueError):
        return False
    return True


def _gen2_sources(directory, model_set):
    sources = []
    for k in range(5):
        names = [f"{prefix}fold{k}.v1m" for prefix in (MODEL_PREFIXES[model_set], *SOURCE_PREFIXES[model_set])]
        for name in names:
            source = directory / name
            if _valid_gen2(source, model_set):
                sources.append(source)
                break
        else:
            raise ValueError(f"{directory} 缺少有效的 {model_set} 权重 {' 或 '.join(names)}，"
                             f"需要 flags={B13_FLAGS} 和 {BLOCK_COUNTS[model_set]} 个 B13 块")
    return sources


def _init_gen2(paths, model_set, from_dir, offline, force):
    directory = paths[0].parent
    if from_dir is None and not force and all(_valid_gen2(p, model_set) for p in paths):
        return paths
    if from_dir is not None:
        sources = _gen2_sources(Path(from_dir).expanduser(), model_set)
    else:
        try:
            sources = _gen2_sources(SIBLING_MODELS, model_set)
        except ValueError:
            sources = None
    hint = (f"请手动将 {model_set}_fold0.v1m 至 {model_set}_fold4.v1m 放入 {directory}，"
            f"或使用 --init-weights --from-dir PATH --model-set {model_set}")
    if sources is None and offline:
        raise FileNotFoundError(f"离线缺少有效的 {model_set} 五折权重。{hint}")
    directory.mkdir(parents=True, exist_ok=True)
    if sources is not None:
        with tempfile.TemporaryDirectory(dir=directory, prefix=f".{model_set}-") as tmp:
            for source, dest in zip(sources, paths):
                staged = Path(tmp) / dest.name
                shutil.copyfile(source, staged)
                check_gen2(load_model(staged), model_set)
            for dest in paths:
                os.replace(Path(tmp) / dest.name, dest)
    else:
        base = os.environ.get("ZHUIFENG_WEIGHTS_BASE_URL", RELEASE_URL).rstrip("/")
        for dest in paths:
            if not force and _valid_gen2(dest, model_set):
                continue
            url = f"{base}/{dest.name}"
            part = dest.with_suffix(".v1m.part")
            try:
                _download(url, part, EXPECTED_V2_SHA256[dest.name])
                check_gen2(load_model(part), model_set)
                os.replace(part, dest)
            except (OSError, HTTPException, ValueError) as exc:
                raise OSError(f"下载或校验 {url} 失败，{exc}。{hint}") from exc
    return paths


def init_weights(weights_dir=WEIGHTS_DIR, *, model_set=DEFAULT_MODEL, offline=False, force=False,
                 from_dir=None):
    """显式初始化。离线模式只允许本地来源。"""
    paths = _paths(model_set, weights_dir)
    if model_set in BLOCK_COUNTS:
        return _init_gen2(paths, model_set, from_dir, offline, force)
    if from_dir is not None:
        raise ValueError("--from-dir 仅用于 m2 或 m3")
    if offline:
        base = select_models("v1", weights_dir)
        for path in base:
            if not _verified(path, EXPECTED_V1_SHA256[path.name]):
                raise ValueError(f"{path} 大小或 SHA-256 校验失败")
    else:
        base = fetch_v1_weights(weights_dir)
    if model_set == "v1":
        return base
    return derive_lat_weights(weights_dir, force=force)
