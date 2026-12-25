"""葵花暖心测压。输入定位和 UTC，输出五折压差与眼区诊断。"""
import argparse
from contextlib import redirect_stdout
import csv
from datetime import UTC, datetime, timedelta
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from zhuifeng_common import open_preview
from 暖心测压 import wc_inputs as wi, wc_plot, wc_weights as weights
from 暖心测压.wc_features import AnchorB13, describe_with_diag, polar_5band_quantiles
from 暖心测压.wc_model import DIAGS, FLAG_B13_EXT, FLAG_LAT_BOUNDED, load_model, predict_ensemble

BATCH_HEADER = ("目标 UTC             扫描 UTC             模式   模型 重定位纬度    经度     偏移      "
                "眼温B13 眼墙差 质量  压差 / 气压")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("paths", nargs="*", help="本地 HSD 文件或目录，自动离线")
    action = p.add_mutually_exclusive_group()
    for name in ("list-storms", "inspect-track", "init-weights"):
        action.add_argument("--" + name, action="store_true")
    loc = p.add_mutually_exclusive_group()
    loc.add_argument("--track", help="UTC,lat,lon;UTC,lat,lon")
    loc.add_argument("--storm", help="气旋编号或本地路径文件")
    loc.add_argument("--track-stdin", action="store_true", help="从标准输入读取 JSON 路径")
    loc.add_argument("--center", nargs=2, type=float, metavar=("LAT", "LON"))
    p.add_argument("--active-storm", type=json.loads, help="配合 --center 和 latest 使用的活跃气旋 JSON")
    p.add_argument("--storm-name")
    p.add_argument("--utc", action="append", help="可重复。UTC、latest、起~止@步长 或 起..止@步长")
    p.add_argument("--model-set", choices=tuple(weights.MODEL_PREFIXES), default=weights.DEFAULT_MODEL)
    p.add_argument("--from-dir", type=Path, help="从本地目录导入 m2 或 m3 五折权重")
    p.add_argument("--center-mode", choices=("geo", "orig"), default="geo")
    p.add_argument("--poci", type=float, help="最外围闭合等压线气压 hPa")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--no-target", action="store_true")
    p.add_argument("--force", action="store_true", help="重新导入 Gen-2 权重或重新派生 lat")
    p.add_argument("--cache", type=Path, default=wi.CACHE)
    p.add_argument("--weights-dir", type=Path, default=weights.WEIGHTS_DIR)
    p.add_argument("--out-dir", type=Path, default=wi.PLOTS)
    p.add_argument("--json", action="store_true")
    p.add_argument("--csv", nargs="?", const="AUTO", metavar="PATH")
    plot_group = p.add_mutually_exclusive_group()
    plot_group.add_argument("--plot", nargs="?", const="AUTO", metavar="PATH", help="保存单帧诊断卡或时序曲线 PNG")
    plot_group.add_argument("--no-plot", action="store_true", help="不生成 PNG 图像")
    p.add_argument("--preview", action="store_true", help="保存图像后调用系统看图预览")
    return p


def replay(a):
    if a.track_stdin:
        raw = json.load(sys.stdin)
        return raw.get("track", raw) if isinstance(raw, dict) else {"points": raw}
    if a.storm:
        if a.offline:
            path = Path(a.storm).expanduser()
            if not path.is_file():
                raise ValueError("离线模式的 --storm 需要本地路径文件")
            return wi.hsd.local_track(path)
        return wi.hsd.replay_track(a.storm)
    raise ValueError("请指定 --storm 或 --track-stdin")


def infer(a, t, latest, pts, scenes, models, crops, *, scene_map=None):
    source = "manual_center" if a.center else "manual_track"
    if a.storm or a.track_stdin:
        source = "replay_track"
    if latest and a.active_storm is not None:
        pts, source = wi.resolve_active_track(a.active_storm, t, offline=a.offline)
    flags = models[0].flags
    use_b13 = bool(flags & FLAG_B13_EXT)
    frames = wi.prepare_frames(t, pts, a.cache, offline=a.offline, enforce_window=a.center is None,
                               local_scenes=scenes, no_target=a.no_target, crops=crops, latest=latest,
                               keep_b5=use_b13 or a.center_mode == "geo")
    anchor = frames[-1]
    mirrored = flags >= FLAG_LAT_BOUNDED and anchor.lat < 0
    sequence = [f.crop.mirrored() if mirrored else f.crop for f in frames]
    anchor_b13 = None
    if a.center_mode == "geo" and anchor.tile is not None:
        b13 = anchor.tile.bt_c[3, ::-1, :] if mirrored else anchor.tile.bt_c[3]
        anchor_b13 = AnchorB13.from_kelvin(b13 + 273.15)
    feat, centers = describe_with_diag(sequence, geo=a.center_mode == "geo", anchor_b13=anchor_b13)
    if not np.isfinite(feat.groups["eye"][len(frames)-1]).any():
        raise wi.ci.MissingScan("目标扫描眼区无有效亮温")
    center = centers[-1]
    native_y = 499.0 - center.wc_y if mirrored else center.wc_y
    tile = anchor.tile
    if use_b13 and tile is None:
        raise wi.ci.MissingScan("目标扫描缺少五波段亮温")
    lat, lon = wi.relocated_latlon(anchor.scene, anchor.lat, anchor.lon, center.wc_x, native_y,
                                   meta=tile.meta if tile is not None else None)
    diagnostics = wi.sample_eye_diagnostics(anchor.scene, lat, lon, tile=tile)
    quantiles = diags = None
    if use_b13:
        kelvin = (tile.bt_c[:, ::-1, :] if mirrored else tile.bt_c) + 273.15
        valid = sequence[-1].valid
        earth = (valid > 0) | np.isfinite(kelvin[3])
        quantiles = polar_5band_quantiles(kelvin, valid, earth, center.wc_x, center.wc_y)
        diags = np.array([np.nan if diagnostics.get(k) is None else diagnostics[k] for k in DIAGS],
                         dtype=np.float64)
    row = predict_ensemble(feat, center, anchor.lat, anchor.lon, models, a.center_mode,
                           b5_quantiles=quantiles, b13_diags=diags)
    row["wc_y"] = float(native_y)
    span = round(float(frames[-1].minutes - frames[0].minutes), 2)
    row.update(storm=a.storm_name or "", target_utc=wi.iso(t), scan_utc=wi.iso(anchor.scene.utc),
               mode=anchor.scene.mode, satellite=anchor.scene.satellite, model_set=a.model_set,
               initial_track_source=source,
               wc_lat=lat, wc_lon=lon, frame_count=len(frames), span_min=span,
               degraded_history=len(frames) < 4 or span < 165.0,
               frame_utc=[wi.iso(f.scene.utc) for f in frames])
    row.update(diagnostics)
    row["quality"] = wi.classify_quality(row)
    if a.poci is not None:
        row.update(poci_hpa=a.poci, mslp_est_hpa=round(a.poci - row["dp_mean"], 2))
    if scene_map is not None:
        scene_map[row["target_utc"]] = anchor.scene
    return row


def _fmt_num(value, fmt):
    return format(value, fmt) if isinstance(value, (int, float)) and math.isfinite(value) else "—"


def format_row(r, *, batch=False):
    if "error" in r:
        return f"{r['target_utc']} 跳过  {r['error']}"
    pressure = f"dP = {r['dp_mean']:.2f} ± {r['dp_std']:.2f} hPa"
    if "poci_hpa" in r:
        pressure += f"  MSLP ≈ {r['mslp_est_hpa']:.2f} hPa（POCI {r['poci_hpa']:.1f}）"
    note = f"  初猜 {r['initial_track_source']}"
    if r["degraded_history"]:
        note += f"  历史帧 {r['frame_count']}/6, 跨度 {r['span_min']:.0f} min，Good 封顶 Fair"
    if r["sealed_anchor"]:
        note += "  云盖封眼，退守路径点"
    if batch:
        b13 = _fmt_num(r.get("b13_max_c"), "+.1f")
        diff_k = _fmt_num(r.get("b13_eye_minus_cdo_k"), ".1f")
        return (f"{r['target_utc']:20} {r['scan_utc']:20} {r['mode']:6} {r['model_set']:4} "
                f"{r['wc_lat']:9.3f} {r['wc_lon']:9.3f} {r['wc_offset_km']:6.1f} km "
                f"{b13:>7} {diff_k:>6} {r['quality']:4}  {pressure}{note}")
    diag = (f"眼区诊断  B13 {_fmt_num(r.get('b13_max_c'), '+.1f')} °C  "
            f"CDO {_fmt_num(r.get('cdo_b13_p10_c'), '+.1f')} °C"
            f"（温差 {_fmt_num(r.get('b13_eye_minus_cdo_k'), '.1f')} K）  "
            f"B16 {_fmt_num(r.get('ahi_eye_b16_p97_c'), '+.1f')} °C  "
            f"天顶角 {_fmt_num(r.get('vza_deg'), '.1f')}°")
    return (f"目标 UTC  {r['target_utc']}  {r['storm']}\n"
            f"扫描 UTC  {r['scan_utc']}  {r['satellite']} {r['mode']}  模型 {r['model_set']}\n"
            f"重定位    {r['wc_lat']:.3f}, {r['wc_lon']:.3f}  偏移 {r['wc_offset_km']:.1f} km"
            f"  质量 {r['quality']}\n{diag}\n{pressure}{note}")


def summary(rows):
    batch = len(rows) > 1
    if batch:
        print(BATCH_HEADER)
    for r in rows:
        print(format_row(r, batch=batch))


def archive(a, rows):
    if a.csv == "AUTO":
        name = re.sub(r"[^\w.-]+", "_", a.storm_name or "").strip("._") or "warm_core"
        t = wi.parse_utc(rows[0]["target_utc"])
        path = wi.RECORDS / f"{name}_{t:%Y%m%d_%H%M}Z.csv"
    else:
        path = Path(a.csv).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    print(f"已保存 CSV  {path}", file=sys.stderr)


def emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))


def run(a):
    a.offline = a.offline or bool(a.paths)
    if a.active_storm is not None:
        active = a.active_storm
        if not a.center or a.paths or (a.utc and [u.strip().lower() for u in a.utc] != ["latest"]):
            raise ValueError("--active-storm 仅用于 --center 和实时 latest")
        if not (isinstance(active, dict) and isinstance(active.get("center"), list)
                and active["center"] == a.center and isinstance(active.get("utc"), str)
                and isinstance(active.get("source"), str) and isinstance(active.get("name"), str)
                and isinstance(active.get("id"), (str, int))):
            raise ValueError("活跃气旋信息不完整或与 --center 不一致")
        wi.parse_utc(active["utc"])
        a.storm_name = a.storm_name or f"{active['id']} {active['name']}".strip()
    if a.force and not a.init_weights:
        raise ValueError("--force 仅用于 --init-weights")
    if a.from_dir is not None and not a.init_weights:
        raise ValueError("--from-dir 仅用于 --init-weights")
    if a.list_storms or a.init_weights:
        if a.paths or a.center or a.track is not None or a.storm or a.track_stdin or a.utc:
            raise ValueError("查询活跃风暴或初始化权重时不能同时指定反演输入")
        if a.list_storms:
            if a.offline:
                raise ValueError("离线模式不能查询活跃风暴")
            emit(wi.hsd.active_storms(read=wi.active_feed, disk_only=True))
        else:
            with redirect_stdout(sys.stderr):
                paths = weights.init_weights(a.weights_dir, model_set=a.model_set,
                                             offline=a.offline, force=a.force, from_dir=a.from_dir)
            if a.json:
                emit(dict(model_set=a.model_set, weights=list(map(str, paths))))
            else:
                print(f"{a.model_set} 五折权重已就绪  {a.weights_dir}")
        return 0
    if a.inspect_track:
        emit(wi.inspect_track(replay(a)))
        return 0
    if a.poci is not None and not math.isfinite(a.poci):
        raise ValueError("POCI 需要有限数值")
    now = datetime.now(UTC)
    if a.center:
        pts = [(now, *wi.validate_latlon(*a.center))]
    elif a.track is not None:
        pts = wi.parse_track_arg(a.track)
    elif a.storm or a.track_stdin:
        track = replay(a)
        pts = wi.track_points_from_replay(track)
        a.storm_name = a.storm_name or track.get("storm")
    else:
        raise ValueError("请指定 --center、--track、--storm 或 --track-stdin")
    scenes = None
    if a.paths:
        scenes = [s for s in wi.ci.local_scenes(a.paths, target=not a.no_target)
                  if s.satellite in ("H08", "H09")]
        if not scenes:
            raise ValueError("未找到本地葵花 8/9 HSD")
    if scenes:
        if a.center:
            default = wi.iso(scenes[-1].utc)
        else:
            margin = timedelta(minutes=60)
            in_win = [s.utc for s in scenes if pts[0][0] - margin <= s.utc <= pts[-1][0] + margin]
            default = wi.iso(max(in_win) if in_win else pts[-1][0])
    else:
        default = "latest" if a.center else wi.iso(pts[-1][0])
    jobs = [(t, raw.strip().lower() == "latest") for raw in a.utc or [default]
            for t in wi.cloud_specs.expand_times(raw, now)]
    models = [load_model(p, mapped=True) for p in weights.select_models(a.model_set, a.weights_dir)]
    expected = "H9V1MOD1" if a.model_set == "v1" else "H9V1MOD2"
    if any(m.format != expected for m in models):
        raise ValueError(f"{a.model_set} 模型集需要五个 {expected} 权重文件")
    if a.model_set == "lat" and not all(weights.is_bounded_lat(m) for m in models):
        raise ValueError("lat 权重与有界纬度模型不匹配，请运行 --init-weights --force 重建有界纬度五折权重")
    if a.model_set in weights.BLOCK_COUNTS:
        for model in models:
            weights.check_gen2(model, a.model_set)
    batch = len(jobs) > 1
    if batch and not a.json:
        print(BATCH_HEADER, flush=True)
    rows, crops, scene_map = [], {}, {}
    for t, latest in jobs:
        try:
            row = infer(a, t, latest, pts, scenes, models, crops, scene_map=scene_map)
        except (OSError, ValueError, EOFError, struct.error) as exc:
            if not batch:
                raise
            row = dict(target_utc=wi.iso(t), error=str(exc))
        rows.append(row)
        if batch and not a.json:
            print(format_row(row, batch=True), flush=True)
    if a.csv:
        archive(a, rows)
    want_plot = (a.plot is not None) or (not a.no_plot and not a.json)
    valid_rows = [r for r in rows if "error" not in r]
    if want_plot and valid_rows:
        png_path = wc_plot.save_plot(
            valid_rows,
            total_count=len(rows),
            storm=a.storm_name or "",
            out_dir=a.out_dir,
            target=a.plot or "AUTO",
            scene_lookup=lambda r: scene_map.get(r["target_utc"]),
        )
        print(f"已保存图像  {png_path}", file=sys.stderr)
        if a.preview:
            open_preview(png_path)
    if a.json:
        emit(rows[0] if len(rows) == 1 else rows)
    elif not batch:
        print(format_row(rows[0], batch=False))
    return int(all("error" in r for r in rows))


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return run(a)
    except (ValueError, OSError, EOFError, struct.error, OverflowError) as exc:
        if a.json or a.inspect_track or a.list_storms:
            emit(dict(error=str(exc)))
        print(f"暖心测压失败  {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
