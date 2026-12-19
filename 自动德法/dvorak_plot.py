"""BD enhancement, measurement rulers and auxiliary center panels."""
from datetime import timedelta
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

import dvorak_rules as rules
from hsd_inputs import NMI_KM, local_xy

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from zhuifeng_common import font

INK, SECONDARY, FRAME = "#17212a", "#425365", "#303d47"
DISCLAIMER = "Unofficial objective diagnostic · For research & enthusiast use only"
SIDE, MAP_X, MAP_Y, PANEL_X = 900, 82, 118, 1256
TABLE_Y = 1054
CENTER_LABELS = {"ir_eye": "红外眼", "ascat_llcc": "ASCAT", "mw_archer": "微波",
                 "vis_cloud_motion": "低云导风", "initial_guess": "初猜"}
LEVELS = ("CDG", "CMG", "W", "B", "LG", "MG", "DG", "OW", "WMG")
CUTS = np.array([-80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 9.])
GRAY = [85, 135, 255, 0, 160, 110, 60, 202, 242]
SPIRAL_PITCH = np.tan(np.deg2rad(10))
SPIRAL_STEP = np.deg2rad(3)


def label(draw, x, y, text, size=20, color=INK, bold=False, width=1200, anchor="lm"):
    face = font(size, bold)
    while face.getlength(text) > width and size > 10:
        size -= 1
        face = font(size, bold)
    draw.text((x, y), text, font=face, fill=color, anchor=anchor)


def bd_gray(t):
    t = np.asarray(t)
    value = np.take(GRAY, np.searchsorted(CUTS, t, side="right"))
    value = np.where(t >= -30.5, 202-93*(t+30.5)/39.5, value)
    value = np.where(t >= 9, np.maximum(48, 242-194*(t-9)/21), value)
    return np.rint(np.where(np.isfinite(t), value, 32)).astype("uint8")


def display_time(utc):
    return "LOCAL" if utc == "LOCAL" else rules.instant(utc).strftime("%Y-%m-%d %H:%M   UTC")


def storm_kind(report):
    if report["ccc"]:
        return "CCC"
    if report["inputs"].get("manual_dt") is not None:
        return "人工 DT"
    if report["pattern"] == "eye":
        return "眼型"
    if report["pattern"] == "embc" and report["CF"] is not None:
        return "嵌入中心型"
    if report["CF"] is not None and report["pattern"] in ("curved_band", "shear"):
        return "曲带型" if report["pattern"] == "curved_band" else "风切型"
    return "无有效 DT"


def cross(draw, x, y, guess=False):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = (0, 8) if guess else (9, 19)
        line = (x+dx*a, y+dy*a, x+dx*b, y+dy*b)
        draw.line(line, (5, 22, 34, 170), 4 if guess else 5)
        draw.line(line, (180, 252, 255, 215) if guess else "#ff7042", 2 if guess else 3)


def draw_ruler(draw, report, center, scale):
    def point(x, y):
        return 450+x*scale, 450-y*scale

    def radial(deg, radius):
        angle = np.radians(deg)
        return point(radius*np.cos(angle), radius*np.sin(angle))

    def stroke(points, color, width=2):
        draw.line(points, (4, 21, 34, 160), width+2)
        draw.line(points, color, width)

    def tick(a, b, color):
        x, y = a
        dx, dy = np.subtract(b, a)
        length = max(np.hypot(dx, dy), .001)
        u, v = -6*dy/length, 6*dx/length
        stroke([(x-u, y-v), (x+u, y+v)], color)

    def measured(points, color):
        stroke(points, color, 3)
        tick(points[0], points[1], color)
        tick(points[-1], points[-2], color)

    x, y = np.asarray(local_xy(*report.get("input_center", center), *center))/NMI_KM
    distance = np.hypot(x, y)
    if np.isfinite(distance) and distance >= 2.-1e-10:
        for d in np.arange(0, min(640, distance*scale), 9):
            draw.line([point(x*f/distance/scale, y*f/distance/scale)
                       for f in (d, min(d+5, distance*scale))], (175, 248, 255, 190))
        cross(draw, *point(x, y), guess=True)

    r = report.get("ruler", {})
    mint, amber = (54, 255, 209, 220), (255, 193, 45, 230)
    if "phase_deg" in r:
        fx, fy = r["focus_offset_nmi"]
        sign = 1 if r["rotation"] == "CCW" else -1
        theta = SPIRAL_STEP*np.arange(r["start_idx"], r["end_idx"]+1)
        radius = r["outer_nmi"]*np.exp(-SPIRAL_PITCH*theta)
        angle = theta+np.deg2rad(r["phase_deg"])
        arc = list(zip(*point(fx+radius*np.cos(angle), fy+sign*radius*np.sin(angle))))
        measured(arc, mint)
        if "cold_start_idx" in r:
            stroke(arc[r["cold_start_idx"]-r["start_idx"]:r["cold_end_idx"]-r["start_idx"]+1], amber, 4)
        u, v = point(fx, fy)
        draw.ellipse((u-4, v-4, u+4, v+4), mint, FRAME)
    elif "dx_nmi" in r:
        measured([(450, 450), point(r["dx_nmi"], r["dy_nmi"])], amber)
    elif "inner_nmi" in r:
        wall = [radial(i*5, radius) for i, radius in enumerate(r["inner_nmi"])]
        stroke(wall+wall[:1], mint, 1)
        angle, a, b = r["chord_deg_nmi"]
        measured([radial(angle, a), radial(angle, b)], amber)
    if "bf" in r and report.get("BF", report.get("auto_bf", 0)) > 0:
        bf = r["bf"]
        for start in range(bf["start_deg"], bf["end_deg"], 6):
            stroke([radial(i, bf["radius_nmi"]) for i in range(start, min(start+3, bf["end_deg"])+1)],
                   (120, 216, 255, 195))


PANEL_KEYS = {"ascat_llcc": "ascat_fix", "mw_archer": "mw_fix", "vis_cloud_motion": "vis_fix"}
PCT_K = [100, 150, 180, 200, 220, 240, 260, 280, 300]
PCT_RGB = [(255, 255, 255), (238, 88, 255), (208, 12, 58), (255, 98, 28), (255, 232, 65),
           (34, 218, 144), (42, 183, 255), (43, 68, 166), (12, 20, 57)]


def pct_image(values):
    channels = [np.interp(values, PCT_K, c) for c in zip(*PCT_RGB)]
    rgb = np.stack(channels, axis=-1)
    rgb[~np.isfinite(values)] = (40, 48, 56)
    return Image.fromarray(rgb.astype("uint8"))


def barb(draw, x, y, u, v, north, color):
    speed = math.hypot(u, v)
    ticks = int(speed*3600/1852/5+.5)
    if not ticks:
        draw.ellipse((x-3, y-3, x+3, y+3), outline=color, width=2)
        return
    dx, dy = -u/speed, v/speed
    side = 1 if north else -1

    def point(length, width=0):
        return x+length*dx-side*width*dy, y+length*dy+side*width*dx

    length = 21
    draw.line([point(0), point(length)], fill=color, width=2)
    while ticks >= 10:
        draw.polygon([point(length), point(length, 10), point(length-5)], fill=color)
        length -= 6
        ticks -= 10
    if ticks == 1 and length == 21:
        length -= 4
    while ticks:
        size = 9 if ticks >= 2 else 4.5
        draw.line([point(length), point(length+size*.45, size)], fill=color, width=2)
        length -= 4
        ticks = max(0, ticks-2)


def draw_panel(image, report, panel):
    source = report["center_source"]
    info = report[PANEL_KEYS[source]]
    vis = source == "vis_cloud_motion"
    wind = source == "ascat_llcc"
    side = SIDE
    left, top = PANEL_X, MAP_Y
    mid = side / 2
    radius = len(panel["field"])*panel["step_km"]/2 if vis else 220 if wind else 160

    def pixel(x, y):
        return mid+mid*x/radius, mid-mid*y/radius

    def locate(center):
        return pixel(*local_xy(*center, *panel["origin"]))

    draw = ImageDraw.Draw(image)
    draw.rectangle((left, 20, left+side, 82), outline=FRAME)
    draw.rectangle((left, TABLE_Y, left+side, TABLE_Y+144), outline=FRAME)
    for y in (TABLE_Y+48, TABLE_Y+96):
        draw.line((left, y, left+side, y), FRAME)
    if wind:
        title = f"ASCAT   /   {info['platform']}    10 m 海面风"
        tile = Image.new("RGB", (side, side), "#0a1a29")
        colors = ["#94b8e3", "#42dcff", "#60efa7", "#ffdf61", "#ff904c", "#ff577b"]
        for i, color in enumerate(colors):
            x = left+20+i*143
            draw.rectangle((x, TABLE_Y+16, x+34, TABLE_Y+32), fill=color, outline=FRAME)
            label(draw, x+45, TABLE_Y+24, f"≥ {10*i} kt", 17)
        detail = f"最大风速 {info['max_wind_kt']:.1f} kt     × 剔除点     粉圈 降雨点"
    elif vis:
        day = info["mode"] == "day_b04"
        title = "低云导风   /   " + ("昼间 B04 反照率" if day else "夜间 B07 − B13 温差")
        field = panel["field"]
        gray = field*255 if day else (field+8)*255/12
        rgb = np.repeat(np.clip(gray, 0, 255)[..., None], 3, axis=2)
        if not day:
            mask = panel["mask"]
            rgb[mask] = rgb[mask]*.35 + np.array([6, 31, 74])*.65
        rgb[~np.isfinite(field)] = (40, 48, 56)
        tile = Image.fromarray(rgb.astype("uint8")).resize((side, side))
        bar = Image.linear_gradient("L").rotate(90).resize((320, 16))
        image.paste(bar, (left+24, TABLE_Y+16))
        draw.rectangle((left+24, TABLE_Y+16, left+344, TABLE_Y+32), outline=FRAME)
        label(draw, left+368, TABLE_Y+24, "0 – 100 %" if day else "−8 – +4 K    深蓝 遮蔽区")
        detail = f"{info['mode']}      有效矢量 {info['n_vectors']}      箭长对应 10 分钟位移"
    else:
        title = f"{info['sensor']}   /   89/91 GHz PCT (K)"
        tile = pct_image(panel["pct"]).resize((side, side), Image.Resampling.NEAREST)
        image.paste(pct_image(np.linspace(100, 300, 801)[None, :]).resize((801, 12)),
                    (left+50, TABLE_Y+6))
        draw.rectangle((left+50, TABLE_Y+6, left+850, TABLE_Y+18), outline=FRAME)
        for k in PCT_K:
            label(draw, left+50+(k-100)*4, TABLE_Y+32, str(k), 16, anchor="mm")
        detail = "ring   " + ("检出" if info["ring_detected"] else "未检出")
    label(draw, left+16, 51, title, 27, bold=True, width=side-32)
    overlay = ImageDraw.Draw(tile, "RGBA")
    for km in range(-200, 201, 50):
        p, _ = pixel(km, 0)
        if 0 < p < side:
            overlay.line((p, 0, p, side), (113, 181, 212, 65))
            overlay.line((0, p, side, p), (113, 181, 212, 65))
            label(draw, left+p, top+side+17, str(km), 15, SECONDARY, anchor="mm")
    if wind:
        for x, y, u, v, weight, lat in zip(*panel["vectors"]):
            px, py = pixel(x, y)
            if not weight:
                overlay.line((px-4, py-4, px+4, py+4), "#938aa5", 2)
                overlay.line((px+4, py-4, px-4, py+4), "#938aa5", 2)
                continue
            if weight < 1:
                overlay.ellipse((px-5, py-5, px+5, py+5), outline="#ff86ed", width=2)
            color = colors[min(5, int(np.hypot(u, v)*.36/NMI_KM))]
            barb(overlay, px, py, u, v, lat >= 0, color)
    elif vis:
        for x, y, u, v in zip(*panel["vectors"]):
            a = pixel(x, y)
            b = pixel(x+.6*u, y+.6*v)
            dx, dy = np.subtract(b, a)*.35
            for color, width in (("#092739", 4), ("#69ffda", 2)):
                overlay.line([a, b], color, width)
                overlay.line([(b[0]-dx-dy*.6, b[1]-dy+dx*.6), b,
                              (b[0]-dx+dy*.6, b[1]-dy-dx*.6)], color, width)
    def mark(center, guess=False):
        x, y = locate(center)
        extent = max(abs(x-mid), abs(y-mid))
        if extent <= mid:
            cross(overlay, x, y, guess)
            return
        # Long advection can carry the fix beyond the fixed observation window.
        x, y = mid+(x-mid)*(mid-60)/extent, mid+(y-mid)*(mid-60)/extent
        overlay.text((x, y), "初猜在图外" if guess else "中心在图外", font=font(16),
                     anchor="mm", fill="#b4fcff" if guess else "#ff7042",
                     stroke_width=2, stroke_fill=INK)

    mark(report["input_center"], guess=True)
    if vis:
        when = rules.instant(report["utc"])-timedelta(minutes=10)
        timing = f"中间帧  {when:%Y-%m-%d %H:%M} UTC"
        legend = "+ 初猜     橙色准星 拟合中心"
    else:
        x, y = locate(info["raw_center"])
        overlay.ellipse((x-12, y-12, x+12, y+12), outline="#ffe463", width=3)
        timing = f"过境  {display_time(info['overpass_utc'])}     Δt {info['dt_hours']:+.2f} h"
        legend = "+ 初猜     O 过境中心     橙色准星 平流后中心"
    mark(info.get("advected_center", info["raw_center"]))
    image.paste(tile, (left, top))
    draw.rectangle((left, top, left+side, top+side), outline=FRAME)
    label(draw, left, 100, f"±{radius:g} km     网格 50 km      {legend}", 17, SECONDARY, width=side)
    label(draw, left+16, TABLE_Y+72, timing, 20, bold=True, width=side-32)
    label(draw, left+16, TABLE_Y+120, f"{detail}      score {info['score']:.3f} / {info['confidence']}",
          19, SECONDARY, width=side-32)


def draw_grid(draw, overlay, center, scale):
    for latitude in (True, False):
        base, other = center if latitude else center[::-1]
        sweep = np.linspace(other-15, other+15, 500)
        for tick in range(round(base)-6, round(base)+7):
            if latitude and abs(tick) > 90:
                continue
            coords = (tick, sweep) if latitude else (sweep, tick)
            x, y = local_xy(*coords, *center)
            u, v = 450+x*scale/NMI_KM, 450-y*scale/NMI_KM
            pts = list(zip(u, v))
            for a, b in zip(pts[::2], pts[1::2]):
                if np.hypot(a[0]-450, a[1]-450) > 22:
                    overlay.line([a, b], (106, 190, 220, 95))
            value = tick if latitude else (tick+180) % 360-180
            suffix = ("N" if value >= 0 else "S") if latitude else ("E" if value >= 0 else "W")
            text = f"{abs(value)}°{suffix}"
            for edge, sign in ((0, -1), (SIDE, 1)):
                if latitude:
                    pos = v[np.argmin(abs(u-edge))]
                    if 12 < pos < SIDE-12:
                        x, y = MAP_X+edge, MAP_Y+pos
                        draw.line((x, y, x+sign*6, y), FRAME)
                        label(draw, x+sign*10, y, text, 15, anchor="rm" if sign < 0 else "lm")
                else:
                    pos = u[np.argmin(abs(v-edge))]
                    if 26 < pos < SIDE-26:
                        x, y = MAP_X+pos, MAP_Y+edge
                        draw.line((x, y, x, y+sign*6), FRAME)
                        label(draw, x, y+sign*19, text, 15, anchor="mm")


def draw_bd_scale(draw):
    x = 1054
    label(draw, x+66, 100, "BD  /  °C", 18, bold=True, anchor="mm")
    for i, level in enumerate(LEVELS):
        y = MAP_Y+i*100
        for j in range(100):
            gray = GRAY[i] if i < 7 else round(GRAY[i]-(93 if i == 7 else 194)*j/99)
            draw.line((x, y+j, x+46, y+j), (gray,)*3)
        label(draw, x+64, y+50, level, 22, bold=True)
        if i:
            draw.line((x, y, x+55, y), FRAME)
            label(draw, x+64, y, f"{CUTS[i-1]:+.1f}", 17, SECONDARY)
    draw.rectangle((x, MAP_Y, x+46, MAP_Y+SIDE), outline=FRAME)


def geometry(r):
    pattern = r["pattern"]
    if pattern == "eye":
        e, ea = (r.get(k, r.get("inputs", {}).get(k)) for k in ("E", "EA"))
        parts = []
        if e is not None and ea is not None:
            parts.append(f"E {e:.1f} / EA {ea:+.1f}")
        if r.get("E_level"):
            level = r["E_level"]
            parts.extend([f"{level} 最窄 {r['widths_nmi'][level]:.1f} nmi",
                          f"眼径 {r['major_nmi']:.1f} × {r['minor_nmi']:.1f} nmi",
                          f"眼温 {r['eye_c']:+.1f} °C"])
        return "    ".join(parts)
    if pattern == "curved_band":
        return (f"主带 {r['wraps']:.2f} 圈    冷带修正 {r['cold_bonus']:+.1f}    10° 对数螺线"
                if r["CF"] else "未找到合格主带")
    if pattern == "shear":
        d = r["distance_nmi"]
        return ("90 nmi 内未找到合格深对流" if d is None else
                f"中心在对流边缘{'内' if d < 0 else '外'} {abs(d):.1f} nmi")
    level = r.get("level")
    return f"{level} 嵌入 {r['depths_nmi'][level]:.1f} nmi" if level else "未达到嵌入门槛"


def draw_table(draw, r):
    def row(index, cells, bold=False):
        y = TABLE_Y + 48*index
        x = 24
        for end, text in cells:
            draw.rectangle((x, y, end, y+48), outline=FRAME)
            label(draw, x+14, y+24, text, 22 if bold else 20, INK if bold else SECONDARY,
                  bold, end-x-28)
            x = end

    def number(value):
        return "—" if value is None else f"{value:.1f}"

    if "CI" in r:
        row(0, [(208, storm_kind(r)), (912, geometry(r)), (1208, r.get("ft_source", "历史"))])
        row(1, [(320, f"DT   {number(r['DT'])}"), (616, f"连续 FT   {r.get('FT_cont', r['FT']):.2f}"),
                (912, f"FT   {r['FT']:.1f}"), (1208, f"CI   {r['CI']:.1f}")], True)
        row(2, [(320, f"1-min   {r['wind_1min_kt']} kt"), (616, f"JMA 10-min   {r['wind_jma_10min_kt']} kt"),
                (912, f"Koba MSLP   {r['mslp_koba_hpa']} hPa"), (1208, f"CI 规则   {r['ci_rule']}")])
    else:
        kind = {"eye": "眼型", "embc": "嵌入中心型", "shear": "风切型", "curved_band": "曲带型"}
        row(0, [(208, kind[r["pattern"]]), (1208, geometry(r))], True)
        bf = (f"自动 BF {r['auto_bf']:.1f}（未计入）" if "auto_bf" in r else "自动 BF 关闭或不适用")
        row(1, [(320, f"RAW-DT / CF   {number(r['CF'])}"), (1208, bf)])
        detail = r.get("prerequisite", "单帧测量    未应用历史强度规则")
        if r["pattern"] == "eye":
            detail = (f"包围环 {r['ring']}    眼区 {r['eye_level']}    轴比 {r['ratio']:.2f}"
                      f"    查表 EA {r['raw_EA']:+.1f}")
        row(2, [(1208, detail)])


def render(path, t, center, step, report):
    panel = report.pop("_panel", None)
    dual = panel and report["center_source"] in PANEL_KEYS
    image = Image.new("RGB", (2180 if dual else 1232, 1230), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 20, 1208, 82), outline=FRAME)
    draw.line((300, 20, 300, 82), FRAME)
    channel = "IR" if report["band"] == "IR" else f"B{report['band']:02}"
    label(draw, 40, 51, f"红外增强  /  BD  {channel}", 25, bold=True, width=245)
    label(draw, 318, 51, report.get("storm") or "单帧测量", 23, bold=True, width=204)
    ns, ew = ("N" if center[0] >= 0 else "S"), ("E" if center[1] >= 0 else "W")
    label(draw, 1192, 51, f"{display_time(report.get('image_utc', report['utc']))}     "
          f"{abs(center[0]):.3f}°{ns}   {abs(center[1]):.3f}°{ew}     "
          f"定心 {CENTER_LABELS[report['center_source']]}", 21, width=650, anchor="rm")
    scale = SIDE/(len(t)*step)
    tile = Image.fromarray(bd_gray(t)).convert("RGB").resize((SIDE, SIDE), Image.Resampling.NEAREST)
    overlay = ImageDraw.Draw(tile, "RGBA")
    draw_grid(draw, overlay, center, scale)
    draw_ruler(overlay, report, center, scale)
    cross(overlay, 450, 450)
    end = 20+30*scale
    overlay.rectangle((10, 835, end+15, 892), (8, 25, 38, 210))
    overlay.text((20, 841), "30 nmi", font=font(17), fill="white")
    overlay.line((20, 870, 20, 880, end, 880, end, 870), "white", 3)
    image.paste(tile, (MAP_X, MAP_Y))
    draw.rectangle((MAP_X, MAP_Y, MAP_X+SIDE, MAP_Y+SIDE), outline=FRAME)
    draw_bd_scale(draw)
    draw_table(draw, report)
    if dual:
        draw_panel(image, report, panel)
    label(draw, image.width/2, 1214, DISCLAIMER, 13, SECONDARY, anchor="mm")
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path)


def _track_points(rows):
    # Like the bulletin, compare only observations with the same averaging period.
    groups = {}
    for i, row in enumerate(rows):
        data = row.get("inputs", {})
        wind = data.get("track_wind_kt", row.get("track_wind_kt"))
        if isinstance(wind, (float, int)) and 0 < wind < math.inf:
            jma = data.get("track_source", row.get("track_source")) == "jma"
            groups.setdefault(jma, []).append((i, wind))
    jma = max(groups, key=lambda key: len(groups[key]), default=False)
    return jma, groups.get(jma, []), len(groups.get(not jma, []))


def _utc_ticks(start, end):
    span = (end-start).total_seconds() / 60
    steps = (1, 2, 5, 10, 15, 30, 60, 120, 180, 360, 720, 1440, 2880, 4320, 7200, 10080)
    step = next((s for s in steps if s >= span/9), math.ceil(span/9/1440)*1440)
    interval = timedelta(minutes=step)
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    tick = midnight + math.ceil((start-midnight)/interval)*interval
    while tick <= end:
        yield tick, tick.strftime("%m-%d %H:%MZ" if step < 60 else "%m-%d %HZ")
        tick += interval


def _dashed(draw, points, color):
    # Continue the same dash across short segments in dense replays.
    phase = 0.
    for (x, y), (x2, y2) in zip(points, points[1:]):
        dx, dy = x2-x, y2-y
        length = math.hypot(dx, dy)
        pos = -phase
        while pos < length:
            if pos+9 > 0 and length:
                a, b = max(0, pos)/length, min(length, pos+9)/length
                draw.line((x+a*dx, y+a*dy, x+b*dx, y+b*dy), color, 2)
            pos += 15
        phase = (phase+length) % 15


def render_timeline(path, storm, rows):
    rows = sorted((r for r in rows if not r.get("seeded") and r.get("CI") is not None),
                  key=lambda r: rules.instant(r["utc"]))
    times = [rules.instant(r["utc"]) for r in rows]
    if len(rows) < 2 or times[0] == times[-1]:
        raise ValueError("绘制强度曲线需要至少两个不同的实测时次")
    jma, observations, excluded = _track_points(rows)
    table, key = (rules.JMA, "wind_jma_10min_kt") if jma else (rules.WIND, "wind_1min_kt")
    period = "JMA 10-min" if jma else "1-min"
    ci = [r.get(key, rules.table_value(table, r["CI"])) for r in rows]
    ft = [rules.table_value(table, r["FT"]) if r.get("FT") is not None else None for r in rows]
    pairs = [(ci[i], wind) for i, wind in observations]
    peak = max([*ci, *(v for v in ft if v is not None), *(v for _, v in observations)])
    spacing = 10 if peak <= 100 else 20
    ceiling = max(60, math.ceil((peak+5)/spacing)*spacing)

    image = Image.new("RGB", (1560, 880), "#ffffff")
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = 94, 1438, 176, 768
    blue, dashed, observed = "#095fac", "#853e86", "#d54b13"
    land, eye, ccc = "#b58949", "#09947e", "#9366bf"

    def x_at(time):
        return left+10 + (right-left-20)*((time-times[0])/(times[-1]-times[0]))

    def y_at(wind):
        return bottom-(bottom-top)*wind/ceiling

    def marker(x, y):
        draw.ellipse((x-6, y-6, x+6, y+6), fill=observed, outline="white", width=2)

    label(draw, 42, 43, f"{storm}    /    强度演变", 32, bold=True, width=730)
    label(draw, 1518, 43, f"{times[0]:%Y-%m-%d %H:%M}  –  {times[-1]:%Y-%m-%d %H:%M} UTC"
          f"     {len(rows)} 帧", 21, SECONDARY, anchor="rm")
    summary = (rules._wind_summary("10m" if jma else "1m", pairs) if pairs else
               f"CI 峰值 {max(ci):g} kt    无有效路径风速")
    if excluded:
        summary += f"    另有 {excluded} 帧风速时距不同，未纳入"
    label(draw, 42, 89, summary, 22, SECONDARY, width=1476)
    draw.line((42, 117, 1518, 117), FRAME)
    label(draw, left, 146, f"风速  /  {period} kt", 20, bold=True)
    label(draw, right, 146, "T / CI", 20, bold=True, anchor="rm")
    draw.line((580, 146, 622, 146), blue, 5)
    label(draw, 632, 146, "CI", 18)
    _dashed(draw, [(690, 146), (732, 146)], dashed)
    label(draw, 742, 146, "FT", 18)
    if pairs:
        marker(817, 146)
        label(draw, 832, 146, "路径", 18)
    for x, color, name in ((930, land, "陆上"), (1050, eye, "红外眼"), (1188, ccc, "CCC")):
        draw.rectangle((x, 142, x+30, 150), fill=color)
        label(draw, x+40, 146, name, 18)

    for wind in range(0, ceiling+1, spacing):
        y = y_at(wind)
        draw.line((left, y, right, y), "#e5ebf0")
        draw.line((left-7, y, left, y), FRAME)
        label(draw, left-14, y, str(wind), 18, anchor="rm")
    # WIND's T1.0 and T1.5 share 25 kt. Give that anchor a single label.
    anchors = {}
    for index, wind in enumerate(table):
        if wind <= ceiling:
            anchors.setdefault(wind, []).append(f"{1+index/2:.1f}")
    for wind, grades in anchors.items():
        y = y_at(wind)
        draw.line((right, y, right+7, y), FRAME)
        label(draw, right+14, y, " / ".join(grades), 16)
    for time, text in _utc_ticks(times[0], times[-1]):
        x = x_at(time)
        draw.line((x, bottom, x, bottom+7), FRAME)
        label(draw, x, bottom+28, text, 17, anchor="mm")

    xs = [x_at(t) for t in times]
    for i, row in enumerate(rows):
        # Land exposure in the rules is attributed to the right endpoint.
        if rules._row_on_land(row):
            start = xs[i-1] if i else xs[i]-5
            draw.rectangle((start, bottom-12, xs[i], bottom-5), fill=land)
        if row.get("ccc") or row.get("pattern") == "eye":
            start = (xs[i-1]+xs[i])/2 if i else xs[i]
            end = (xs[i]+xs[i+1])/2 if i+1 < len(rows) else xs[i]
            draw.rectangle((start, bottom-23, end, bottom-16), fill=ccc if row.get("ccc") else eye)

    draw.line([(x, y_at(v)) for x, v in zip(xs, ci)], blue, 5, joint="curve")
    points = []
    for x, value in zip(xs, ft):
        if value is None:
            _dashed(draw, points, dashed)
            points = []
        else:
            points.append((x, y_at(value)))
    _dashed(draw, points, dashed)
    for i, wind in observations:
        marker(xs[i], y_at(wind))
    draw.rectangle((left, top, right, bottom), outline=FRAME, width=2)
    label(draw, image.width/2, 828, "UTC", 17, bold=True, anchor="mm")
    label(draw, image.width/2, 859, DISCLAIMER, 13, SECONDARY, anchor="mm")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path)
