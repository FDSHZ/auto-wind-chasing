"""AHI、AMI 和 AGRI 云图命令行入口和正北向上切平面版面。"""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from functools import lru_cache
from http.client import HTTPException
from itertools import groupby
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import sys
from xml.etree.ElementTree import ParseError

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import cloud_inputs as inputs, cloud_recipes as recipes, cloud_specs as specs
    from . import cloud_h5 as h5
else:
    import cloud_inputs as inputs
    import cloud_h5 as h5
    import cloud_recipes as recipes
    import cloud_specs as specs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "出图"
BACKGROUND = "#FFFFFF"
INK = "#000000"
BAND_TAGS = dict(BD="BAND13", OTT="BAND13", VIS="BAND03", EVIS="BAND03",
                 PVIS="B07/13/15", PVISB="B07/13/15", AWV="B08-10")
SAT_NAMES = dict(H08="HIMAWARI-8", H09="HIMAWARI-9", GK2A="GK-2A", FY4A="FY-4A", FY4B="FY-4B")
_font = lru_cache(maxsize=48)(inputs.font)
FRAME_ERRORS = (OSError, EOFError, ValueError, HTTPException, ParseError)


def _latin_only(text):
    return all(ord(ch) < 128 or ch in "°−" for ch in text)


def _latin_font_candidates(bold=False):
    if sys.platform == "darwin":
        yield "/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0
        name = "Arial Bold.ttf" if bold else "Arial.ttf"
        yield f"/System/Library/Fonts/Supplemental/{name}", 0
    elif sys.platform == "win32":
        folder = PureWindowsPath(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        names = ("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")
        for name in names:
            yield str(folder / name), 0
    else:
        names = (("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf") if bold
                 else ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"))
        for name in names:
            yield name, 0


@lru_cache(maxsize=48)
def _latin_font(size, bold=False):
    for name, index in _latin_font_candidates(bold):
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    return _font(size, bold)


def chart_font(text, size, bold=False):
    if not os.environ.get("ZHUIFENG_FONT") and _latin_only(text):
        return _latin_font(size, bold)
    return _font(size, bold)


def time_tag(utc):
    return utc.strftime("%Y%m%d_%H%M%SZ" if utc.second else "%Y%m%d_%H%MZ")


def _clean_name(name):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name or "").strip(" .")[:80].rstrip(" .")
    if re.match(r"^(?:CON|PRN|AUX|NUL|COM\d|LPT\d)(?:\.|$)", name, re.I):
        name = "_" + name
    return name


def output_path(out_dir, storm, utc, kind, satellite, width_km):
    tag, name = time_tag(utc), _clean_name(storm)
    suffix = "_特写" if width_km <= 350 else "_全景" if width_km >= 1500 and kind != "AWV" else ""
    stem = "_".join(filter(None, (name, tag, kind, satellite)))
    return Path(out_dir) / name / tag / f"{stem}{suffix}.png"


def side_pixels(spec):
    step = 0.5 if spec.kind in ("VIS", "EVIS") else 1
    return min(1600, max(720, round(spec.width_km / step)))


def make_grid(center, width_km, side):
    dx = width_km / side
    axis = (np.arange(side) - (side-1)/2) * dx
    lat, lon = inputs.hsd.xy_to_latlon(axis[None, :], -axis[:, None], *center)
    return lat, lon, dx


def _label(draw, x, y, message, size=15, fill=INK, anchor="lm", bold=False):
    draw.text((x, y), message, font=chart_font(message, size, bold), fill=fill, anchor=anchor)


def _degree(value, lat, precision=0, omit_zero_dir=False):
    if not lat:
        value = (value + 180) % 360 - 180
    rounded = round(abs(value), precision)
    if omit_zero_dir and (rounded == 0 or (not lat and rounded == 180)):
        return f"{rounded:.{precision}f}°"
    cardinal = ("N" if value >= 0 else "S") if lat else ("E" if value >= 0 else "W")
    return f"{rounded:.{precision}f}°{cardinal}"


def _grid(tile, draw, left, top, lat, lon, width, center, show_grid=False):
    """默认仅画主图外侧紧凑短刻度与度数标签；传入 --grid 时才叠加淡细虚线。"""
    side = tile.width
    step = next(s for s in (0.2, 0.5, 1, 2, 5, 10) if width/111/s <= 8)
    lon = (lon-center[1]+180) % 360 - 180 + center[1]
    overlay = Image.new("RGBA", tile.size) if show_grid else None
    d = ImageDraw.Draw(overlay) if overlay else None
    for is_lat, values in ((True, lat), (False, lon)):
        bins = np.floor(values/step).astype("i4")
        if d is not None:
            ys, xs = np.nonzero(np.diff(bins, axis=0 if is_lat else 1))
            keep = (xs if is_lat else ys) % 13 < 6
            d.point(list(zip(xs[keep].tolist(), ys[keep].tolist())), fill=(210, 220, 230, 95))
        edge = bins[:, 0] if is_lat else bins[-1]
        last = -100
        for pos in np.flatnonzero(np.diff(edge)):
            if pos < 12 or pos > side-12 or pos-last < (32 if is_lat else 57):
                continue
            last = pos
            value = max(edge[pos], edge[pos+1])*step
            text = _degree(value, is_lat, int(step < 1), omit_zero_dir=True)
            if is_lat:
                py = top + int(pos)
                draw.line((left-6, py, left-1, py), fill=INK, width=1)
                _label(draw, left-9, py, text, 13, INK, anchor="rm")
            else:
                px = left + int(pos)
                draw.line((px, top+side+1, px, top+side+6), fill=INK, width=1)
                _label(draw, px, top+side+17, text, 13, INK, anchor="mm")
    if overlay is not None:
        tile.paste(overlay, mask=overlay)


def _legend(image, draw, x, top, side, legend):
    bar_w = 20
    _label(draw, x + bar_w // 2, top - 13, "°C", 13, INK, anchor="mm")
    if "levels" in legend:
        count = len(legend["levels"])
        for j in range(count):
            i = count - 1 - j
            y0, y1 = top + round(j * side / count), top + round((j + 1) * side / count)
            for row in range(y0, y1):
                if i == 8:
                    value = round(48 + 194 * (row - y0) / max(1, y1 - y0 - 1))
                elif i == 7:
                    value = round(109 + 93 * (row - y0) / max(1, y1 - y0 - 1))
                else:
                    value = legend["gray"][i]
                draw.line((x, row, x + bar_w - 1, row), fill=(value,) * 3)
            _label(draw, x + bar_w + 7, (y0 + y1) // 2, legend["levels"][i], 12, INK, anchor="lm")
            if j:
                cut = legend["cuts"][i]
                draw.line((x + bar_w, y0, x + bar_w + 4, y0), fill=INK, width=1)
                _label(draw, x + bar_w + 7, y0, f"{cut:g}", 12, INK, anchor="lm")
    else:
        warm, cold = legend["warm"], legend["cold"]
        bar = Image.fromarray(legend["lut"][:, None, :]).resize((bar_w, side))
        image.paste(bar, (x, top))
        for t in range(100, -101, -10):
            if cold <= t <= warm:
                ty = top + round((warm - t) * (side - 1) / (warm - cold))
                draw.line((x + bar_w, ty, x + bar_w + 4, ty), fill=INK, width=1)
                _label(draw, x + bar_w + 7, ty, f"{t}", 12, INK, anchor="lm")
    draw.rectangle((x - 1, top - 1, x + bar_w, top + side), outline=INK, width=1)


def _right_stat_line(kind, stats, zenith, resolution=None):
    if kind in ("BD", "OTT"):
        if stats.get("Teye") is not None and stats.get("Tmin") is not None:
            return f"[Teye, Tmin] = ({stats['Teye']:.1f}, {stats['Tmin']:.1f}) °C"
        if stats.get("Tmax") is not None and stats.get("Tmin") is not None:
            return f"[Tmax, Tmin] = ({stats['Tmax']:.1f}, {stats['Tmin']:.1f}) °C"
        if stats.get("Tmin") is not None:
            return f"Tmin = {stats['Tmin']:.1f}°C"
        return ""
    if kind == "AWV":
        if stats.get("WVmax") is not None and stats.get("Tmin") is not None:
            return f"[WVmax, Tmin] = ({stats['WVmax']:.1f}, {stats['Tmin']:.1f}) °C"
        if stats.get("Tmin") is not None:
            return f"Tmin = {stats['Tmin']:.1f}°C"
        return ""
    if kind in ("PVIS", "PVISB"):
        if stats.get("Tmin") is not None:
            return f"Tmin = {stats['Tmin']:.1f}°C | SZA = {zenith:.1f}°"
        return f"SZA = {zenith:.1f}°"
    return f"SZA = {zenith:.1f}° | Res = {resolution:.1f}km"


def _band_tag(scene, kind, channels):
    if scene.satellite == "GK2A":
        if kind == "AWV":
            return "WV063-073"
        if kind in ("PVIS", "PVISB"):
            return "SW038/IR105/123"
        return channels[0]
    if scene.satellite in ("FY4A", "FY4B"):
        sep = "-" if kind == "AWV" else "/"
        parts = (channels[0], channels[-1]) if kind == "AWV" else channels
        return "C" + sep.join(c[1:] for c in parts)
    return BAND_TAGS[kind]


def _mode(scene, channels):
    parts = []
    for c in channels:
        for part in scene.band_modes.get(c, scene.mode).split("/"):
            if part and part not in parts:
                parts.append(part)
    return "/".join(parts)


def render_png(path, product, scene, spec, center, storm, zenith, lat, lon, show_grid=False, channels=None):
    side = len(lat)
    left, top, bottom = 60, 70, 38
    right = 92 if product.legend else 22
    width = left + side + right
    image = Image.new("RGB", (width, top + side + bottom), BACKGROUND)
    draw = ImageDraw.Draw(image)
    sat_name = SAT_NAMES.get(scene.satellite, scene.satellite)
    channels = channels or list(specs.channels(scene.satellite, spec.bands, scene.files).values())
    tag = _band_tag(scene, spec.kind, channels)
    left_top = f"{sat_name} {tag} {spec.kind} ({_mode(scene, channels).upper()}, {spec.width_km}km)"
    left_bottom = f"Time: {scene.utc.strftime('%Y/%m/%d %H:%M:%SZ')}"
    _label(draw, left, 24, left_top, 22, INK, anchor="lm", bold=True)
    _label(draw, left, 50, left_bottom, 19, INK, anchor="lm")
    resolution = scene.resolution(channels[0]) if spec.kind in ("VIS", "EVIS") else None
    right_top = _right_stat_line(spec.kind, product.stats, zenith, resolution)
    coords = f"{_degree(center[0], True, 2)}, {_degree(center[1], False, 2)}"
    if storm:
        name = storm.upper() if _latin_only(storm) else storm
        name = name[:24] + "…" if len(name) > 25 else name
        right_bottom = f"{name} | {coords}"
    else:
        right_bottom = f"Center: {coords}"
    _label(draw, left + side, 25, right_top, 15, INK, anchor="rm")
    _label(draw, left + side, 50, right_bottom, 15, INK, anchor="rm")
    tile = Image.fromarray(product.rgb)
    _grid(tile, draw, left, top, lat, lon, spec.width_km, center, show_grid=show_grid)
    image.paste(tile, (left, top))
    draw.rectangle((left - 1, top - 1, left + side, top + side), outline=INK, width=1)
    if product.legend:
        _legend(image, draw, left + side + 12, top, side, product.legend)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def _iso(t):
    return t.isoformat().replace("+00:00", "Z")


def load_track(args):
    if args.track_stdin:
        data = json.load(sys.stdin)
        track = data.get("track", data) if isinstance(data, dict) else {"points": data}
    elif args.storm:
        track = inputs.hsd.replay_track(args.storm)
    else:
        return None
    if not isinstance(track, dict) or not isinstance(track.get("points"), list) or not track["points"]:
        raise ValueError("路径中没有有效定位")
    points = []
    for p in track["points"]:
        if not isinstance(p, dict) or not isinstance(p.get("utc"), str):
            raise ValueError("路径点需要 UTC 时间与经纬度")
        try:
            point = inputs.hsd.track_point(specs.parse_utc(p["utc"]), float(p["lat"]), float(p["lon"]),
                                           p.get("wind_kt"), p.get("status", ""), p.get("storm_class"))
        except (TypeError, KeyError) as exc:
            raise ValueError("路径点坐标或风速无效") from exc
        points.append(point)
    return dict(track, storm=args.storm_name or track.get("storm") or "",
                points=sorted(points, key=lambda p: p["utc"]))


def _visible(center, utc, sat, scene=None):
    if scene is not None:
        return h5.on_disk(center, scene.sub_lon)
    if sat in ("himawari", "auto") and utc >= inputs.START and inputs.hsd.on_disk(*center):
        return True
    return sat in ("gk2a", "auto") and utc >= h5.START and h5.on_disk(center, 128.2)


def inspect_track(track, sat="himawari", scenes=()):
    if not track:
        raise ValueError("请指定 --storm 或 --track-stdin")
    points = track["points"]

    def visible(center, utc):
        if scenes:
            return any(_visible(center, utc, sat, s) for s in scenes)
        return _visible(center, utc, sat)

    disk = [p["utc"] for p in points if visible((p["lat"], p["lon"]), specs.parse_utc(p["utc"]))]
    example = None
    if disk:
        start, end = specs.parse_utc(disk[0]), specs.parse_utc(disk[-1])
        middle = start + (end-start)/2
        example = _iso(middle) if visible(track_center(track, middle), middle) else disk[len(disk)//2]
    return dict(storm=track.get("storm", ""), start_utc=points[0]["utc"], end_utc=points[-1]["utc"],
                disk_start_utc=disk[0] if disk else None, disk_end_utc=disk[-1] if disk else None,
                example_utc=example, track=track)


def _unit_vector(point):
    lat, lon = map(math.radians, (point["lat"], point["lon"]))
    return np.array([math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)])


def track_center(track, utc):
    points = track["points"]
    prev = points[0]
    for p in points:
        t = specs.parse_utc(p["utc"])
        if t == utc:
            return p["lat"], p["lon"]
        if t > utc:
            t0 = specs.parse_utc(prev["utc"])
            if t0 == t:
                break
            f = (utc-t0)/(t-t0)
            # 在大圆平面内以起点和单位切向量为基，按时间比例旋转。
            a, b = _unit_vector(prev), _unit_vector(p)
            dot = a @ b
            tangent = b - dot*a
            length = np.linalg.norm(tangent)
            if length < 1e-14:
                if dot < 0:
                    raise ValueError("路径点互为对跖点，无法确定唯一大圆航线")
                return prev["lat"], prev["lon"]
            angle = f * math.atan2(length, dot)
            x, y, z = math.cos(angle)*a + math.sin(angle)*tangent/length
            return (math.degrees(math.atan2(z, math.hypot(x, y))),
                    (math.degrees(math.atan2(y, x))+180) % 360 - 180)
        prev = p
    # 允许十分钟档的就近回退落在端点外。
    if abs(utc-specs.parse_utc(prev["utc"])) <= timedelta(minutes=10):
        return prev["lat"], prev["lon"]
    raise ValueError("观测时刻超出路径时间范围")


def _skip(skipped, reason):
    skipped.append(reason)
    print(reason, file=sys.stderr, flush=True)


def _resolve(center, track, requested, utc, skipped=None, *, sat="himawari", scene=None):
    center = tuple(center) if center else track_center(track, utc)
    if not (-90 <= center[0] <= 90 and -180 <= center[1] <= 360
            and _visible(center, utc, sat, scene)):
        raise ValueError("图心或时刻超出所选卫星的可用范围")
    z = inputs.solar_zenith(*center, utc)
    usable = []
    for spec in specs.expand_presets(requested, z):
        reason = specs.skip_reason(spec.kind, z)
        if reason:
            if skipped is not None:
                _skip(skipped, reason)
        else:
            usable.append(spec)
    return center, z, usable


def scene_plan(center, track, requested, utc, *, sat="himawari"):
    """预估缓存和下载共用同一套图心、昼夜与画幅规则，实际渲染时才报告跳过项。"""
    center, _, usable = _resolve(center, track, requested, utc, sat=sat)
    bands = {b for s in usable for b in s.bands}
    band_widths = {b: max(s.width_km for s in usable if b in s.bands) for b in bands}
    return center, bands, band_widths


def _local_jobs(scenes, plan):
    """同星同帧的局部域和全圆盘并存时，优先选择完整覆盖且波段齐全的局部域。"""
    for (t, sat), group in groupby(scenes, key=lambda s: (s.utc, s.satellite)):
        choices = {s.mode: s for s in group}
        if len(choices) == 1:
            yield t, next(iter(choices.values()))
            continue
        center, bands, width = plan(t)
        target, full = (choices["LA"], choices["FD"]) if sat == "GK2A" else (choices["Target"], choices["FLDK"])
        channels = set(specs.channels(sat, bands).values())
        if channels and channels.issubset(target.files):
            if sat == "GK2A":
                probe = min(channels, key=lambda c: (c == "VI006", c))
                header = h5.validate_gk(target.files[probe][0])
            else:
                header = inputs.read_hsd_header(target.files[min(bands)][0])
            max_width = max(width.values(), default=0) if isinstance(width, dict) else width
            if inputs.target_covers(header, center, max_width):
                yield t, target
                continue
        yield t, full


def render_scene(args, scene, track, requested):
    skipped = []
    center, z, usable = _resolve(args.center, track, requested, scene.utc, skipped, scene=scene)
    storm = args.storm_name or (track or {}).get("storm", "")
    groups = {}
    paths = {}
    for spec in usable:
        mapping = specs.channels(scene.satellite, spec.bands, scene.files)
        missing = sorted(set(mapping.values()) - scene.files.keys())
        if missing:
            names = "、".join(f"B{b:02d}" if isinstance(b, int) else b for b in missing)
            _skip(skipped, f"缺少本地波段 {names}，跳过 {spec.kind}")
            continue
        groups.setdefault((spec.width_km, side_pixels(spec)), []).append((spec, mapping))
        paths[spec] = output_path(args.out_dir, storm, scene.utc, spec.kind, scene.satellite, spec.width_km)
    repeated = Counter(paths.values())
    records = {}
    for (width, side), group in groups.items():
        lat, lon, dx = make_grid(center, width, side)
        bands = {}
        actual = {}
        band_info = {}
        sun = None
        for spec, mapping in group:
            for b, channel in mapping.items():
                if b not in bands:
                    if isinstance(channel, int):
                        bands[b] = inputs.sample_band_bilinear(scene.files[b], lat, lon)
                        actual[b] = channel
                    else:
                        meta = {}
                        bands[b], actual[b] = h5.sample_band(scene, channel, lat, lon, info=meta)
                        if meta:
                            band_info[actual[b]] = meta
            if 3 in spec.bands and sun is None:
                sun = inputs.solar_zenith_grid(lat, lon, scene.utc).astype("f4")
            valid = np.isfinite(bands[13 if 13 in spec.bands else spec.bands[0]])
            if spec.kind == "AWV":
                for b in mapping:
                    valid |= np.isfinite(bands[b])
            if not valid.any():
                _skip(skipped, f"窗口内无有效像素，跳过 {spec.kind}")
                continue
            subset = {b: bands[b] for b in mapping}
            channels = [actual[b] for b in mapping]
            spec_modes = {c: band_info[c]["mode"] for c in channels if c in band_info and "mode" in band_info[c]}
            spec_res = {c: band_info[c]["resolution_km"] for c in channels
                        if c in band_info and band_info[c].get("resolution_km") is not None}
            view = replace(scene, band_modes={**scene.band_modes, **spec_modes},
                           resolution_km={**scene.resolution_km, **spec_res}) if (spec_modes or spec_res) else scene
            product = recipes.render_recipe(spec.kind, subset, dx_km=dx, lat=lat, lon=lon, zenith=sun)
            if not args.no_coast:
                recipes.overlay_coast(product.rgb, lat, lon, valid)
            path = paths[spec]
            if repeated[path] > 1:
                path = path.with_stem(f"{path.stem}_{width}km")
            render_png(path, product, view, spec, center, storm, z, lat, lon,
                       show_grid=args.grid, channels=channels)
            records[spec] = dict(kind=spec.kind, width_km=width, path=str(path),
                                 stats=product.stats, utc=_iso(scene.utc), satellite=scene.satellite,
                                 mode=_mode(view, channels), channels=channels,
                                 resolution_km={c: view.resolution(c) for c in channels})
            del product, subset
        del bands, lat, lon, sun
    outputs = [records[s] for s in usable if s in records]
    used_modes = []
    for r in outputs:
        for part in r["mode"].split("/"):
            if part and part not in used_modes:
                used_modes.append(part)
    frame_mode = "/".join(used_modes) if used_modes else scene.mode
    return dict(utc=_iso(scene.utc), satellite=scene.satellite, mode=frame_mode, center=center,
                solar_zenith_deg=z, storm=storm, outputs=outputs, skipped=skipped,
                output_pngs=[r["path"] for r in outputs])


def run(args):
    if args.list_storms:
        if args.sat == "himawari":
            return inputs.hsd.active_storms(disk_only=True)
        data = inputs.hsd.active_storms(disk_only=False)
        storms = [row for row in data["storms"] if h5.on_disk(row["center"], 128.2)
                  or (args.sat == "auto" and inputs.hsd.on_disk(*row["center"]))]
        # 保留源站读取失败等提示，并给出筛选后的数量。
        label = "GK-2A" if args.sat == "gk2a" else "葵花或 GK-2A"
        status = f"{data.get('status', '')}（{label} 可视范围内 {len(storms)} 条）"
        return dict(data, storms=storms, status=status)
    track = load_track(args)
    # argparse 的 --specs 可变参数可能收进紧随其后的拖入路径。
    words = []
    for value in args.specs:
        if value.lower().endswith((".dat", ".dat.bz2", ".nc", ".hdf")) or Path(value).expanduser().is_dir():
            args.paths.append(value)
        elif words and (words[-1].endswith((",", "，")) or value.startswith((",", "，"))
                        or re.fullmatch(r"(?:e|w|wide|全景|\d+)(?:[,，].*)?", value, re.I)):
            words[-1] += " " + value
        else:
            words.append(value)
    scenes = []
    if args.paths:
        paths = []
        for item in args.paths:
            paths.extend([item] if Path(item).expanduser().exists() else inputs.split_dragged_paths(item))
        scenes = inputs.local_scenes(paths, target=not args.no_target)
    if args.inspect_track:
        return inspect_track(track, args.sat, scenes)
    if not args.center and not track:
        raise ValueError("请提供 --center LAT LON 或气旋路径")
    requested = specs.parse_specs(words or ["all"])
    latest = (args.utc or "latest").strip().lower() == "latest"
    seconds = {"himawari": 150, "gk2a": 120, "auto": 30}[args.sat]
    times = specs.expand_times(args.utc or "latest", latest_seconds=seconds)

    def plan(t):
        return scene_plan(args.center, track, requested, t, sat="auto" if args.paths else args.sat)

    if args.paths:
        if args.utc:
            wanted = {scenes[-1].utc} if latest and scenes else set(times)
            scenes = [s for s in scenes if s.utc in wanted]
        if not scenes:
            raise ValueError("本地文件中没有符合所选时次和模式的扫描")
        jobs = list(_local_jobs(scenes, plan))
    else:
        jobs = [(t, None) for t in times]
    frames = []
    seen = set()
    for i, (t, scene) in enumerate(jobs, 1):
        if len(jobs) > 1:
            print(f"[{i}/{len(jobs)}] 正在处理 {_iso(t)}…", file=sys.stderr, flush=True)
        try:
            if scene is None:
                scene = h5.fetch_scene(t, plan, args.cache, sat=args.sat, target=not args.no_target, latest=latest)
            key = scene.utc, scene.satellite
            if key in seen:
                continue
            frames.append(render_scene(args, scene, track, requested))
            seen.add(key)
        except FRAME_ERRORS as exc:
            if len(jobs) == 1:
                raise
            skipped = []
            _skip(skipped, f"{_iso(t)} 跳过：{exc}")
            frames.append(dict(utc=_iso(t), satellite=None, mode=None, outputs=[], output_pngs=[],
                               skipped=skipped))
    if len(frames) == 1:
        return frames[0]
    return dict(frames=frames, utc=None, satellite=None, mode=None,
                **{k: [r for frame in frames for r in frame[k]]
                   for k in ("outputs", "output_pngs", "skipped")})


def main(argv=None):
    parser = argparse.ArgumentParser(description="向日葵 AHI、GK-2A AMI 和风云 AGRI 云图")
    parser.add_argument("paths", nargs="*", help="本地 HSD、.nc、.HDF 文件或目录")
    parser.add_argument("--sat", choices=("himawari", "gk2a", "auto"), default="himawari")
    parser.add_argument("--center", nargs=2, type=float, metavar=("LAT", "LON"))
    parser.add_argument("--storm", metavar="ID_OR_TRACK")
    parser.add_argument("--storm-name")
    parser.add_argument("--utc", help="UTC、latest 或 起~止@步长")
    parser.add_argument("--specs", nargs="+", default=["all"], help="如 BD VIS:400 AWV:w 或 all:500")
    parser.add_argument("--cache", type=Path, default=inputs.CACHE)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    for flag in ("list-storms", "inspect-track", "track-stdin", "grid", "no-coast", "no-target", "no-preview", "json"):
        parser.add_argument("--"+flag, action="store_true")
    args = parser.parse_args(argv)
    structured = args.json or args.list_storms or args.inspect_track
    try:
        result = run(args)
    except FRAME_ERRORS as exc:
        if structured:
            print(json.dumps(dict(error=str(exc), outputs=[], output_pngs=[], skipped=[]), ensure_ascii=False))
        else:
            print(f"云图制图失败：{exc}", file=sys.stderr)
        return 1
    if structured:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        for line in result["output_pngs"]:
            print(line)
        if not args.no_preview and len(result["output_pngs"]) == 1:
            inputs.open_preview(Path(result["output_pngs"][0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
