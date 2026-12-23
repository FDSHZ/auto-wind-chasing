"""静轨暖心测压业务风出图：单帧暖心反差廓线+BD切图面板与多帧时序折线图（纯 Pillow 2× 超采样）。"""
from datetime import timedelta
from functools import lru_cache
import math
import os
from pathlib import Path, PureWindowsPath
import re
import statistics
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from zhuifeng_common import font
from . import wc_inputs as wi

INK = "#000000"
SUBINK = "#1a1a1a"
GRID = "#e6e6e6"
PROFILE_RED = "#c82829"
DP_NAVY = "#1b4f8c"
DP_FILL = (27, 79, 140, 36)
MSLP_GREEN = "#1b5e4a"
MSLP_FILL = (27, 94, 74, 36)
SEALED_GRAY = "#666666"
SEALED_FILL = (102, 102, 102, 24)

SAT_FULL = {"H08": "HIMAWARI-8", "H09": "HIMAWARI-9"}
QUALITY_COLOR = {"Good": "#1b7837", "Fair": "#b35806", "Poor": "#8c2d04"}

BD_LEVELS = ("CDG", "CMG", "W", "B", "LG", "MG", "DG", "OW", "WMG")
BD_CUTS = np.array([-80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 9.0])
BD_GRAY = [85, 135, 255, 0, 160, 110, 60, 202, 242]

CHANNELS = (
    ("B08 (6.2 µm)", "ahi_relief_b08_p97_k", "ahi_eye_b08_p97_c"),
    ("B09 (6.9 µm)", "ahi_relief_b09_p97_k", "ahi_eye_b09_p97_c"),
    ("B10 (7.3 µm)", "ahi_relief_b10_p97_k", "ahi_eye_b10_p97_c"),
    ("B16 (13.3 µm)", "ahi_relief_b16_p97_k", "ahi_eye_b16_p97_c"),
)

_cjk_font = lru_cache(maxsize=64)(font)


def _latin_only(text):
    return all(ord(ch) < 128 or ch in "°−–±·µΔσ" for ch in text)


def _latin_candidates(bold=False):
    if sys.platform == "darwin":
        name = "Arial Bold.ttf" if bold else "Arial.ttf"
        yield f"/System/Library/Fonts/Supplemental/{name}", 0
        yield "/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0
    elif sys.platform == "win32":
        folder = PureWindowsPath(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for name in (("arialbd.ttf", "segoeuib.ttf") if bold else ("arial.ttf", "segoeui.ttf")):
            yield str(folder / name), 0
    else:
        for name in (("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf") if bold
                     else ("DejaVuSans.ttf", "LiberationSans-Regular.ttf")):
            yield name, 0


@lru_cache(maxsize=64)
def _latin_font(size, bold=False):
    for name, index in _latin_candidates(bold):
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    return _cjk_font(size, bold)


def chart_font(text, size, bold=False):
    if not os.environ.get("ZHUIFENG_FONT") and _latin_only(text):
        return _latin_font(size, bold)
    return _cjk_font(size, bold)


def label(draw, x, y, text, size=16, color=INK, bold=False, width=1400, anchor="lm", **kwargs):
    face = chart_font(text, size, bold)
    while face.getlength(text) > width and size > 11:
        size -= 1
        face = chart_font(text, size, bold)
    draw.text((x, y), text, font=face, fill=color, anchor=anchor, **kwargs)
    return face


def rotated_ylabel(base, cx, cy, text, size=18, color=INK, bold=False):
    face = chart_font(text, size, bold)
    bbox = face.getbbox(text)
    tw = max(1, math.ceil(bbox[2] - bbox[0]) + 8)
    th = max(1, math.ceil(bbox[3] - bbox[1]) + 8)
    patch = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    pd.text((4 - bbox[0], 4 - bbox[1]), text, font=face, fill=color)
    rot = patch.rotate(90, expand=True)
    base.alpha_composite(rot, (round(cx - rot.width / 2), round(cy - rot.height / 2)))


def bd_gray(t):
    t = np.asarray(t)
    value = np.take(BD_GRAY, np.searchsorted(BD_CUTS, t, side="right"))
    value = np.where(t >= -30.5, 202 - 93 * (t + 30.5) / 39.5, value)
    value = np.where(t >= 9.0, np.maximum(48, 242 - 194 * (t - 9.0) / 21.0), value)
    return np.rint(np.where(np.isfinite(t), value, 36)).astype("uint8")


def _clean_name(name):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name or "").strip(" .")[:80].rstrip(" .")
    if re.match(r"^(?:CON|PRN|AUX|NUL|COM\d|LPT\d)(?:\.|$)", name, re.I):
        name = "_" + name
    return name


def _display_storm(storm, fallback="UNNAMED"):
    s = (storm or "").strip()
    if not s:
        return fallback
    return s.upper() if _latin_only(s) else s


def _time_tag(utc_str):
    t = wi.parse_utc(utc_str)
    return t.strftime("%Y%m%d_%H%M%SZ" if t.second else "%Y%m%d_%H%MZ")


def _fmt_coord(lat, lon):
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.2f}°{ns}, {abs(lon):.2f}°{ew}"


def _fmt_val(value, unit="", *, signed=False, digits=1):
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "--"
    prefix = "+" if signed and value >= 0 else ""
    suffix = f" {unit}" if unit else ""
    return f"{prefix}{value:.{digits}f}{suffix}"


def _dashed_hi(draw, points, color, width=4, dash=16, gap=11):
    phase = 0.0
    step = dash + gap
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        pos = -phase
        while pos < length:
            if pos + dash > 0:
                a = max(0.0, pos) / length
                b = min(length, pos + dash) / length
                draw.line((x1 + a * dx, y1 + a * dy, x1 + b * dx, y1 + b * dy), fill=color, width=width)
            pos += step
        phase = (phase + length) % step


def _dotted_hi(draw, x0, x1, y, color, r=2.2, step=10):
    x = x0
    while x <= x1:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        x += step


def _cross_hi(draw, x, y, *, guess=False):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = (0, 13) if guess else (14, 32)
        seg = (x + dx * a, y + dy * a, x + dx * b, y + dy * b)
        draw.line(seg, fill=(0, 0, 0, 190), width=6 if guess else 7)
        draw.line(seg, fill=(130, 245, 255, 235) if guess else "#ff4d1a", width=3 if guess else 4)


def _draw_bd_bar(draw, left, top, width, height):
    n = len(BD_LEVELS)
    for i, level in enumerate(BD_LEVELS):
        x0 = left + round(i * width / n)
        x1 = left + round((i + 1) * width / n)
        span = max(1, x1 - x0)
        for col in range(x0, x1):
            frac = (col - x0) / max(1, span - 1)
            if i < 7:
                g = BD_GRAY[i]
            elif i == 7:
                g = round(202 - 93 * frac)
            else:
                g = round(242 - 194 * frac)
            draw.line((col, top, col, top + height), fill=(g, g, g))
        label(draw, (x0 + x1) / 2, top + height + 16, level, 13, INK, bold=True, anchor="mm")
        if i:
            draw.line((x0, top - 4, x0, top + height), fill=INK, width=1)
            cut = BD_CUTS[i - 1]
            text = f"{cut:+.0f}" if cut == int(cut) else f"{cut:+.1f}"
            label(draw, x0, top - 12, text, 12, INK, anchor="mm")
    label(draw, left + width + 8, top - 12, "°C", 12, INK, anchor="lm")
    draw.rectangle((left, top, left + width, top + height), outline=INK, width=1)


def render_single_card(path, row, b13_grid=None, *, half_km=120.0):
    """业务风单帧双栏图：左侧四通道暖心反差廓线与纯文本读数块，右侧 B13 BD 眼区切图。"""
    w, h = 1380, 770
    base = Image.new("RGBA", (w, h), "#ffffff")
    draw = ImageDraw.Draw(base)

    # 左栏：Warm-Core Contrast Profile
    l_left, l_right, l_top, l_bot = 138, 734, 66, 686
    pw, ph = l_right - l_left, l_bot - l_top
    label(draw, (l_left + l_right) / 2, 34, "Warm-Core Contrast Profile", 21, INK, bold=True, anchor="mm")

    reliefs = [row.get(rk) for _, rk, _ in CHANNELS]
    finite_r = [v for v in reliefs if isinstance(v, (int, float)) and math.isfinite(v)]
    min_r = min(finite_r, default=0.0)
    max_r = max(finite_r, default=50.0)
    x_min = min(-5.0, math.floor((min_r - 5.0) / 10.0) * 10.0)
    raw_hi = x_min + max(65.0, (max(max_r, 10.0) - x_min) / 0.78)
    x_step = 10 if raw_hi - x_min <= 85 else 20
    x_max = math.ceil(raw_hi / x_step) * x_step

    def x_at(val):
        return l_left + pw * ((val - x_min) / (x_max - x_min))

    y_nodes = (352, 448, 544, 640)

    tick_start = math.ceil(x_min / x_step) * x_step
    for xv in range(int(tick_start), int(x_max) + 1, x_step):
        px = round(x_at(xv))
        if l_left < px < l_right:
            draw.line((px, l_top, px, l_bot), fill=GRID, width=1)
        draw.line((px, l_bot, px, l_bot + 5), fill=INK, width=1)
        label(draw, px, l_bot + 19, str(xv), 15, INK, anchor="mm")

    for yn, (ch_name, _, _) in zip(y_nodes, CHANNELS):
        draw.line((l_left, yn, l_right, yn), fill=GRID, width=1)
        draw.line((l_left - 5, yn, l_left, yn), fill=INK, width=1)
        label(draw, l_left - 10, yn, ch_name, 15, INK, anchor="rm")

    # 2x 超采样绘制 0 K 基准线、反差廓线、空心圆点与点状引线
    hi_prof = Image.new("RGBA", (pw * 2, ph * 2), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hi_prof)
    if x_min < 0 < x_max:
        zx = (x_at(0.0) - l_left) * 2
        _dashed_hi(hd, [(zx, (308 - l_top) * 2), (zx, ph * 2)], "#bdbdbd", width=2, dash=10, gap=8)

    pts_hi = []
    valid_nodes = []
    for yn, (_, rk, _) in zip(y_nodes, CHANNELS):
        rv = row.get(rk)
        if isinstance(rv, (int, float)) and math.isfinite(rv):
            px = x_at(rv)
            pts_hi.append(((px - l_left) * 2, (yn - l_top) * 2))
            valid_nodes.append((px, yn, rv))

    sealed = bool(row.get("sealed_anchor"))
    curve_color = SEALED_GRAY if sealed else PROFILE_RED
    if len(pts_hi) >= 2:
        if sealed:
            _dashed_hi(hd, pts_hi, curve_color, width=5, dash=16, gap=11)
        else:
            hd.line(pts_hi, fill=curve_color, width=6, joint="curve")

    place_right_flags = []
    for (hx, hy), (px, yn, rv) in zip(pts_hi, valid_nodes):
        txt = f"{rv:+.1f} K"
        tw = chart_font(txt, 16, True).getlength(txt)
        on_right = (px + 42 + tw <= l_right - 8)
        place_right_flags.append((on_right, txt))
        if on_right:
            _dotted_hi(hd, hx + 16, hx + 58, hy, curve_color)
        else:
            _dotted_hi(hd, hx - 58, hx - 16, hy, curve_color)
        hd.ellipse((hx - 10, hy - 10, hx + 10, hy + 10), fill="#ffffff", outline=curve_color, width=4)

    base.alpha_composite(hi_prof.resize((pw, ph), Image.Resampling.LANCZOS), (l_left, l_top))
    draw = ImageDraw.Draw(base)

    for (px, yn, _), (on_right, txt) in zip(valid_nodes, place_right_flags):
        if on_right:
            label(draw, px + 35, yn, txt, 16, curve_color, bold=True, anchor="lm")
        else:
            label(draw, px - 35, yn, txt, 16, curve_color, bold=True, anchor="rm")

    # 左上无框纯白底业务读数块（不画圆角、不画边框、不用彩色底胶囊）
    draw.rectangle((l_left + 8, l_top + 8, l_right - 8, 296), fill="#ffffff")
    tx = l_left + 20
    sat_name = SAT_FULL.get(row.get("satellite", ""), row.get("satellite", "AHI"))
    scan_dt = wi.parse_utc(row["scan_utc"])
    storm_disp = _display_storm(row.get("storm"), "SINGLE-FRAME")

    e08 = _fmt_val(row.get("ahi_eye_b08_p97_c"), signed=True)
    e09 = _fmt_val(row.get("ahi_eye_b09_p97_c"), signed=True)
    e10 = _fmt_val(row.get("ahi_eye_b10_p97_c"), signed=True)
    e16 = _fmt_val(row.get("ahi_eye_b16_p97_c"), signed=True)

    label(draw, tx, 90, f"{sat_name} {row['mode'].upper()}   {scan_dt:%Y-%m-%d %H:%M:%SZ}",
          16, INK, bold=True, width=556)
    label(draw, tx, 118, f"TC: {storm_disp}   ({_fmt_coord(row['wc_lat'], row['wc_lon'])}, dR = {row['wc_offset_km']:.1f} km)",
          15, INK, width=556)
    label(draw, tx, 146, f"Sat Zenith = {row['vza_deg']:.1f}°   Model = H9dP-{row['model_set']} ({row['frame_count']}/6 scans)",
          15, INK, width=556)
    label(draw, tx, 174, (f"B13 Max = {_fmt_val(row.get('b13_max_c'), '°C', signed=True)}   "
                          f"CDO = {_fmt_val(row.get('cdo_b13_p10_c'), '°C', signed=True)}   "
                          f"ΔTB = {_fmt_val(row.get('b13_eye_minus_cdo_k'), 'K')}"),
          15, INK, width=556)
    label(draw, tx, 202, f"Eye P97 (°C):  B08={e08}  B09={e09}  B10={e10}  B16={e16}",
          15, INK, width=556)

    dp_line = f"ΔP = {row['dp_mean']:.1f} ± {row['dp_std']:.1f} hPa"
    if "mslp_est_hpa" in row:
        dp_line += f"   MSLP = {row['mslp_est_hpa']:.1f} hPa (POCI {row['poci_hpa']:.1f})"
    label(draw, tx, 234, dp_line, 17, INK, bold=True, width=556)

    q = row.get("quality", "Poor")
    q_prefix = "Quality: "
    pf = label(draw, tx, 266, q_prefix, 16, INK)
    qx = tx + pf.getlength(q_prefix)
    qf = label(draw, qx, 266, q, 16, QUALITY_COLOR.get(q, INK), bold=True)
    flag_note = ("   [Cloud-sealed fallback]" if sealed
                 else f"   [Short span {row['span_min']:.0f}m]" if row.get("degraded_history") else "")
    if flag_note:
        label(draw, qx + qf.getlength(q), 266, flag_note, 15, SUBINK)

    draw.rectangle((l_left, l_top, l_right, l_bot), outline=INK, width=1)
    label(draw, (l_left + l_right) / 2, 736, "Eye - Eyewall TB Contrast (K)", 17, INK, anchor="mm")

    # 右栏：Band 13 BD 眼区切图
    r_left, r_top, r_side = 796, 66, 540
    r_right, r_bot = r_left + r_side, r_top + r_side
    label(draw, (r_left + r_right) / 2, 34, f"Band 13 (10.4 µm) BD  [±{half_km:g} km]",
          21, INK, bold=True, anchor="mm")

    if b13_grid is None:
        tile = Image.new("RGBA", (r_side, r_side), "#202428")
        td = ImageDraw.Draw(tile)
        label(td, r_side / 2, r_side / 2, "NO BAND 13 DATA", 18, "#ffffff", anchor="mm")
    else:
        tile = Image.fromarray(bd_gray(b13_grid)).convert("RGBA").resize(
            (r_side, r_side), Image.Resampling.NEAREST
        )

    scale = r_side / (2.0 * half_km)
    mid = r_side / 2.0
    for km in (-100, -50, 0, 50, 100):
        pos = round(mid + km * scale)
        if 0 < pos < r_side:
            draw.line((r_left + pos, r_bot, r_left + pos, r_bot + 5), fill=INK, width=1)
            draw.line((r_left - 5, r_top + pos, r_left, r_top + pos), fill=INK, width=1)
            km_txt = f"{km:+d} km" if km == 100 else (f"{km:+d}" if km else "0")
            label(draw, r_left + pos, r_bot + 19, km_txt, 14, INK, anchor="mm")

    hi_tile = Image.new("RGBA", (r_side * 2, r_side * 2), (0, 0, 0, 0))
    htd = ImageDraw.Draw(hi_tile)
    gx_km, gy_km = wi.hsd.local_xy(row["lat"], row["lon"], row["wc_lat"], row["wc_lon"])
    dist_km = math.hypot(gx_km, gy_km)
    if math.isfinite(dist_km) and dist_km >= 2.0:
        gx = (mid + gx_km * scale) * 2
        gy = (mid - gy_km * scale) * 2
        _dashed_hi(htd, [(mid * 2, mid * 2), (gx, gy)], (130, 245, 255, 210), width=3, dash=11, gap=8)
        if 14 <= gx <= r_side * 2 - 14 and 14 <= gy <= r_side * 2 - 14:
            _cross_hi(htd, gx, gy, guess=True)
    _cross_hi(htd, mid * 2, mid * 2, guess=False)
    tile.alpha_composite(hi_tile.resize((r_side, r_side), Image.Resampling.LANCZOS))

    # 左下无底框描边比例尺
    td = ImageDraw.Draw(tile)
    bar_x0, bar_y = 20, r_side - 20
    bar_x1 = round(bar_x0 + 30.0 * scale)
    td.line((bar_x0, bar_y - 7, bar_x0, bar_y, bar_x1, bar_y, bar_x1, bar_y - 7), fill="#000000", width=4)
    td.line((bar_x0, bar_y - 7, bar_x0, bar_y, bar_x1, bar_y, bar_x1, bar_y - 7), fill="#ffffff", width=2)
    label(td, (bar_x0 + bar_x1) / 2, bar_y - 14, "30 km", 14, "#ffffff", bold=True, anchor="mm",
          stroke_width=2, stroke_fill="#000000")

    base.paste(tile, (r_left, r_top))
    draw.rectangle((r_left, r_top, r_right, r_bot), outline=INK, width=1)
    _draw_bd_bar(draw, r_left, 658, r_side, 28)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(path, format="PNG", optimize=True)
    return path


def _utc_ticks(start, end):
    span = (end - start).total_seconds() / 60.0
    steps = (1, 2, 5, 10, 15, 20, 30, 60, 120, 180, 360, 720, 1440, 2880, 4320, 7200, 10080)
    step = next((s for s in steps if s >= span / 8.0), max(1, math.ceil(span / 8.0 / 1440.0) * 1440))
    interval = timedelta(minutes=step)
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    tick = midnight + math.ceil((start - midnight) / interval) * interval
    while tick <= end:
        yield tick, tick.strftime("%m-%d %H:%MZ" if step < 60 else "%m-%d %HZ")
        tick += interval


def _nice_axis(lo_val, hi_val, *, zero_floor=False, top_headroom=0.16, bot_headroom=0.10, min_span=24.0):
    raw_span = max(10.0, hi_val - lo_val)
    lo_pad = lo_val - max(3.0, bot_headroom * raw_span)
    hi_pad = hi_val + max(3.5, top_headroom * raw_span)
    if hi_pad - lo_pad < min_span:
        extra = 0.5 * (min_span - (hi_pad - lo_pad))
        lo_pad -= extra
        hi_pad += extra
    if zero_floor and 0.0 <= lo_val and lo_pad < 18.0:
        lo_pad = 0.0
    span = max(min_span, hi_pad - lo_pad)
    step = 5 if span <= 40 else 10 if span <= 95 else 20
    axis_lo = math.floor(lo_pad / step) * step
    if zero_floor and lo_val >= 0.0 and axis_lo < 0.0:
        axis_lo = 0.0
    axis_hi = math.ceil(hi_pad / step) * step
    if axis_hi - axis_lo < 3 * step:
        axis_hi = axis_lo + 3 * step
    return float(axis_lo), float(axis_hi), int(step)


def _split_contiguous(times):
    dts = [(b - a).total_seconds() / 60.0 for a, b in zip(times, times[1:]) if b > a]
    med = statistics.median(dts) if dts else 60.0
    gap_limit = max(180.0, 3.0 * med)
    groups = [[0]]
    for i in range(1, len(times)):
        dt = (times[i] - times[i - 1]).total_seconds() / 60.0
        if dt > gap_limit:
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


def _draw_plain_pointer(draw, px, py, text, box, *, prefer_up=True):
    """仿静轨暖心帖 47 楼：细直线引出纯黑无框极值文字，仅垫极薄白底遮挡网格线。"""
    left, top, right, bot = box
    place_left = px > left + 0.58 * (right - left)
    dx = -34 if place_left else 34
    if prefer_up:
        dy = 22 if py - top < 34 else -18
    else:
        dy = -22 if bot - py < 34 else 18
    tx = px + dx
    ty = min(bot - 16, max(top + 16, py + dy))

    face = chart_font(text, 15, True)
    tw = face.getlength(text)
    if place_left:
        x0, x1 = tx - tw - 4, tx + 2
        anchor = "rm"
        lx = tx - 3
    else:
        x0, x1 = tx - 2, tx + tw + 4
        anchor = "lm"
        lx = tx + 3
    draw.line((px, py, tx, ty), fill=INK, width=1)
    draw.rectangle((x0, ty - 10, x1, ty + 10), fill="#ffffff")
    draw.text((lx, ty), text, font=face, fill=INK, anchor=anchor)


def _render_series_subplot(base, draw, box, xs, rows, values, stds, axis, color, fill_rgba,
                           best_idx, callout_text, *, prefer_up=True):
    left, top, right, bot = box
    lo, hi, step = axis
    pw, ph = right - left, bot - top

    def y_rel(v):
        return ph - ph * ((v - lo) / (hi - lo))

    for yv in range(int(lo), int(hi) + 1, step):
        py = round(top + y_rel(yv))
        if top < py < bot:
            draw.line((left, py, right, py), fill=GRID, width=1)
        draw.line((left - 5, py, left, py), fill=INK, width=1)
        label(draw, left - 10, py, str(yv), 15, INK, anchor="rm")

    hi_layer = Image.new("RGBA", (pw * 2, ph * 2), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hi_layer)

    groups = _split_contiguous([wi.parse_utc(r["scan_utc"]) for r in rows])

    for grp in groups:
        if len(grp) == 1:
            i = grp[0]
            hx = (xs[i] - left) * 2
            hy = y_rel(values[i]) * 2
            hy_lo = y_rel(values[i] - stds[i]) * 2
            hy_hi = y_rel(values[i] + stds[i]) * 2
            c = SEALED_GRAY if rows[i].get("sealed_anchor") else color
            hd.line((hx, hy_hi, hx, hy_lo), fill=c, width=3)
            hd.ellipse((hx - 7, hy - 7, hx + 7, hy + 7),
                       fill="#ffffff" if rows[i].get("degraded_history") else c,
                       outline=c, width=3)
            continue

        sub_runs = []
        for a, b in zip(grp, grp[1:]):
            is_sealed = bool(rows[a].get("sealed_anchor") or rows[b].get("sealed_anchor"))
            if sub_runs and sub_runs[-1][0] == is_sealed:
                sub_runs[-1][1].append(b)
            else:
                sub_runs.append((is_sealed, [a, b]))

        for is_sealed, idxs in sub_runs:
            upper = [((xs[i] - left) * 2, y_rel(values[i] + stds[i]) * 2) for i in idxs]
            lower = [((xs[i] - left) * 2, y_rel(values[i] - stds[i]) * 2) for i in reversed(idxs)]
            hd.polygon(upper + lower, fill=SEALED_FILL if is_sealed else fill_rgba)
            pts = [((xs[i] - left) * 2, y_rel(values[i]) * 2) for i in idxs]
            if is_sealed:
                _dashed_hi(hd, pts, SEALED_GRAY, width=4, dash=16, gap=11)
            else:
                hd.line(pts, fill=color, width=5, joint="curve")

    # 仅在历史不足帧打空心小圆（仿 47 楼），普通连续帧不堆圆点
    for i, r in enumerate(rows):
        if r.get("degraded_history") and not r.get("sealed_anchor"):
            hx = (xs[i] - left) * 2
            hy = y_rel(values[i]) * 2
            hd.ellipse((hx - 7, hy - 7, hx + 7, hy + 7), fill="#ffffff", outline=color, width=3)

    bx = (xs[best_idx] - left) * 2
    by = y_rel(values[best_idx]) * 2
    b_color = SEALED_GRAY if rows[best_idx].get("sealed_anchor") else color
    hd.ellipse((bx - 9, by - 9, bx + 9, by + 9), fill=b_color)

    base.alpha_composite(hi_layer.resize((pw, ph), Image.Resampling.LANCZOS), (left, top))
    draw.rectangle((left, top, right, bot), outline=INK, width=1)
    _draw_plain_pointer(draw, xs[best_idx], top + y_rel(values[best_idx]),
                        callout_text, box, prefer_up=prefer_up)


def render_timeline(path, storm, rows, *, skipped_count=0):
    """业务风多帧时序图：纯黑字+细轴框+旋转纵轴标题+无框极值引线。"""
    valid = sorted(
        (r for r in rows if "error" not in r),
        key=lambda r: (wi.parse_utc(r["scan_utc"]), wi.parse_utc(r["target_utc"])),
    )
    times = [wi.parse_utc(r["scan_utc"]) for r in valid]
    if len(valid) < 2 or times[0] == times[-1]:
        raise ValueError("绘制暖心时序曲线至少需要两个不同扫描时刻")

    has_poci = all("mslp_est_hpa" in r and "poci_hpa" in r for r in valid)
    w, h = 1520, (870 if has_poci else 495)
    base = Image.new("RGBA", (w, h), "#ffffff")
    draw = ImageDraw.Draw(base)

    left, right = 112, 1480
    pad_x = 24

    def x_at(t):
        return left + pad_x + (right - left - 2 * pad_x) * ((t - times[0]) / (times[-1] - times[0]))

    xs = [x_at(t) for t in times]

    unsealed_indices = [i for i, r in enumerate(valid) if not r.get("sealed_anchor")]
    pool = unsealed_indices if unsealed_indices else list(range(len(valid)))
    best_idx = max(pool, key=lambda i: valid[i]["dp_mean"])
    best = valid[best_idx]
    best_t = times[best_idx]
    fb_tag = " [fallback]" if not unsealed_indices else ""

    storm_disp = _display_storm(storm, "H9DP WARM-CORE")
    main_title = (f"{storm_disp}  |  Pressure Deficit & Central Pressure"
                  if has_poci else f"{storm_disp}  |  Pressure Deficit ΔP")
    label(draw, left, 30, main_title, 23, INK, bold=True, width=1020)

    sats = "/".join(dict.fromkeys(r.get("satellite", "AHI") for r in valid))
    models_used = "/".join(dict.fromkeys(r.get("model_set", "lat") for r in valid))
    skip_str = f", skipped {skipped_count}" if skipped_count else ""
    sub = (f"{sats} AHI · H9dP-{models_used} · "
           f"{times[0]:%Y-%m-%d %H:%MZ} – {times[-1]:%Y-%m-%d %H:%MZ} (N = {len(valid)}{skip_str})")
    if has_poci:
        pocis = sorted({round(float(r["poci_hpa"]), 1) for r in valid})
        poci_txt = f"{pocis[0]:.1f}" if len(pocis) == 1 else f"{pocis[0]:.1f}–{pocis[-1]:.1f}"
        sub += f" · POCI = {poci_txt} hPa"
    label(draw, left, 62, sub, 15, SUBINK, width=940)

    # 右上按需精简图例（仅在数据实际出现封眼或历史不足时显示对应图例项）
    any_sealed = any(r.get("sealed_anchor") for r in valid)
    any_degraded = any(r.get("degraded_history") and not r.get("sealed_anchor") for r in valid)
    cursor = right
    if any_degraded:
        txt = "< 6 scans"
        f_leg = label(draw, cursor, 62, txt, 14, INK, anchor="rm")
        cx = cursor - f_leg.getlength(txt) - 10
        draw.ellipse((cx - 4, 58, cx + 4, 66), fill="#ffffff", outline=DP_NAVY, width=2)
        cursor = cx - 22
    if any_sealed:
        txt = "Cloud-sealed"
        f_leg = label(draw, cursor, 62, txt, 14, INK, anchor="rm")
        lx1 = cursor - f_leg.getlength(txt) - 8
        lx0 = lx1 - 28
        for off in (0, 11, 22):
            draw.line((lx0 + off, 62, min(lx1, lx0 + off + 7), 62), fill=SEALED_GRAY, width=2)
        cursor = lx0 - 22
    txt = "5-fold ± 1σ"
    f_leg = label(draw, cursor, 62, txt, 14, INK, anchor="rm")
    lx1 = cursor - f_leg.getlength(txt) - 8
    lx0 = lx1 - 30
    draw.rectangle((lx0, 56, lx1, 68), fill="#dce5f0")
    draw.line((lx0, 62, lx1, 62), fill=DP_NAVY, width=2)

    dp_vals = [r["dp_mean"] for r in valid]
    dp_stds = [r["dp_std"] for r in valid]
    dp_axis = _nice_axis(
        min(v - s for v, s in zip(dp_vals, dp_stds)),
        max(v + s for v, s in zip(dp_vals, dp_stds)),
        zero_floor=True,
        top_headroom=0.16,
        bot_headroom=0.10,
    )

    ticks = list(_utc_ticks(times[0], times[-1]))
    top1, bot1 = 92, 426

    for t_tick, _ in ticks:
        px = round(x_at(t_tick))
        if left < px < right:
            draw.line((px, top1, px, bot1), fill=GRID, width=1)
        if has_poci:
            draw.line((px, bot1, px, bot1 + 5), fill=INK, width=1)

    dp_callout = f"{best['dp_mean']:.1f} ± {best['dp_std']:.1f} hPa · {best_t:%m-%d %H:%M}Z{fb_tag}"
    _render_series_subplot(
        base, draw, (left, top1, right, bot1), xs, valid, dp_vals, dp_stds, dp_axis,
        DP_NAVY, DP_FILL, best_idx, dp_callout, prefer_up=True,
    )
    rotated_ylabel(base, 36, (top1 + bot1) / 2, "Pressure deficit ΔP (hPa)", 17, INK)

    if has_poci:
        top2, bot2 = 466, 800
        for t_tick, _ in ticks:
            px = round(x_at(t_tick))
            if left < px < right:
                draw.line((px, top2, px, bot2), fill=GRID, width=1)
        p_vals = [r["mslp_est_hpa"] for r in valid]
        p_axis = _nice_axis(
            min(v - s for v, s in zip(p_vals, dp_stds)),
            max(v + s for v, s in zip(p_vals, dp_stds)),
            zero_floor=False,
            top_headroom=0.10,
            bot_headroom=0.16,
        )
        p_callout = f"{best['mslp_est_hpa']:.1f} ± {best['dp_std']:.1f} hPa · {best_t:%m-%d %H:%M}Z{fb_tag}"
        _render_series_subplot(
            base, draw, (left, top2, right, bot2), xs, valid, p_vals, dp_stds, p_axis,
            MSLP_GREEN, MSLP_FILL, best_idx, p_callout, prefer_up=False,
        )
        rotated_ylabel(base, 36, (top2 + bot2) / 2, "Derived central pressure (hPa)", 17, INK)
        axis_bot = bot2
    else:
        axis_bot = bot1

    draw = ImageDraw.Draw(base)
    for t_tick, t_text in ticks:
        px = round(x_at(t_tick))
        draw.line((px, axis_bot, px, axis_bot + 5), fill=INK, width=1)
        label(draw, px, axis_bot + 21, t_text, 15, INK, anchor="mm")

    label(draw, (left + right) / 2, axis_bot + 49, "UTC", 16, INK, bold=True, anchor="mm")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(path, format="PNG", optimize=True)
    return path


def default_plot_path(out_dir, storm, valid_rows, *, timeline):
    clean = _clean_name(storm)
    folder = Path(out_dir) / clean if clean else Path(out_dir)
    prefix = clean or "warm_core"
    if timeline:
        ordered = sorted(valid_rows, key=lambda r: wi.parse_utc(r["scan_utc"]))
        t0 = _time_tag(ordered[0]["scan_utc"])
        t1 = _time_tag(ordered[-1]["scan_utc"])
        return folder / f"{prefix}_{t0}-{t1}_H9dP.png"
    tag = _time_tag(valid_rows[-1]["scan_utc"])
    return folder / f"{prefix}_{tag}_H9dP.png"


def save_plot(valid_rows, *, total_count, storm="", out_dir=wi.PLOTS, target="AUTO", scene_lookup=None):
    times = {wi.parse_utc(r["scan_utc"]) for r in valid_rows}
    timeline = len(valid_rows) >= 2 and len(times) >= 2
    if target == "AUTO":
        path = default_plot_path(out_dir, storm, valid_rows, timeline=timeline)
    else:
        path = Path(target).expanduser()
    if timeline:
        skipped = max(0, total_count - len(valid_rows))
        return render_timeline(path, storm, valid_rows, skipped_count=skipped)
    row = valid_rows[-1]
    scene = scene_lookup(row) if scene_lookup is not None else None
    b13 = wi.sample_b13_cutout(scene, row["wc_lat"], row["wc_lon"]) if scene is not None else None
    return render_single_card(path, row, b13)
