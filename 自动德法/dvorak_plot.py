"""BD enhancement, measurement rulers and auxiliary center panels."""
from datetime import timedelta
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import dvorak_rules as rules
from hsd_inputs import NMI_KM, local_xy

CENTER_LABELS = {"ir_eye": "红外眼", "ascat_llcc": "ASCAT", "mw_archer": "微波",
                 "vis_cloud_motion": "低云导风", "initial_guess": "初猜"}
LEVELS = ("CDG", "CMG", "W", "B", "LG", "MG", "DG", "OW", "WMG")
CUTS = np.array([-80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 9.])
GRAY = [85, 135, 255, 0, 160, 110, 60, 202, 242]
SPIRAL_PITCH = np.tan(np.deg2rad(10))
SPIRAL_STEP = np.deg2rad(3)


def bd_gray(t):
    t = np.asarray(t)
    value = np.take(GRAY, np.searchsorted(CUTS, t, side="right"))
    value = np.where(t >= -30.5, 202-93*(t+30.5)/39.5, value)
    value = np.where(t >= 9, np.maximum(48, 242-194*(t-9)/21), value)
    return np.rint(np.where(np.isfinite(t), value, 32)).astype("uint8")


def font(size, bold=False):
    weight = "Medium" if bold else "Light"
    for name, index in [(f"/System/Library/Fonts/STHeiti {weight}.ttc", 1),
                        ("/System/Library/Fonts/PingFang.ttc", 0), ("msyh.ttc", 0)]:
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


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
    return "PT / MET"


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
        draw.ellipse((u-4, v-4, u+4, v+4), mint, "#112636")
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
    rgb[~np.isfinite(values)] = (17, 38, 54)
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


def draw_panel(image, label, report, panel):
    source = report["center_source"]
    info = report[PANEL_KEYS[source]]
    vis = source == "vis_cloud_motion"
    wind = source == "ascat_llcc"
    side = 800
    radius = len(panel["field"])*panel["step_km"]/2 if vis else 220 if wind else 160

    def pixel(x, y):
        return 400+400*x/radius, 400-400*y/radius

    def locate(center):
        return pixel(*local_xy(*center, *panel["origin"]))

    draw = ImageDraw.Draw(image)
    draw.line((1260, 28, 1260, 1136), "#345265", 2)
    if wind:
        title = f"ASCAT   /   {info['platform']}    10 m 海面风"
        tile = Image.new("RGB", (side, side), "#0a1a29")
        colors = ["#94b8e3", "#42dcff", "#60efa7", "#ffdf61", "#ff904c", "#ff577b"]
        for i, color in enumerate(colors):
            label(1290+i*114, 941, f"≥ {10*i}", 19, color, True)
        label(1980, 941, "kt", 19)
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
        rgb[~np.isfinite(field)] = (17, 38, 54)
        tile = Image.fromarray(rgb.astype("uint8")).resize((side, side))
        label(1290, 941, "黑 → 白    " + ("0 – 100 %" if day else "−8 – +4 K    深蓝 遮蔽区"), 19)
        detail = f"{info['mode']}      有效矢量 {info['n_vectors']}      箭长对应 10 分钟位移"
    else:
        title = f"{info['sensor']}   /   89/91 GHz PCT (K)"
        tile = pct_image(panel["pct"]).resize((side, side), Image.Resampling.NEAREST)
        image.paste(pct_image(np.linspace(100, 300, 761)[None, :]).resize((761, 14)), (1300, 912))
        for k in PCT_K:
            label(1284+(k-100)*3.8, 947, str(k), 16)
        detail = "ring   " + ("检出" if info["ring_detected"] else "未检出")
    label(1280, 44, title, 30, "#64e4cd", True, 810)
    overlay = ImageDraw.Draw(tile, "RGBA")
    for km in range(-200, 201, 50):
        p, _ = pixel(km, 0)
        if 0 < p < side:
            overlay.line((p, 0, p, side), (113, 181, 212, 65))
            overlay.line((0, p, side, p), (113, 181, 212, 65))
            label(1280+p, 899, str(km), 14, "#bbced7")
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
        extent = max(abs(x-400), abs(y-400))
        if extent <= 400:
            cross(overlay, x, y, guess)
            return
        # Long advection can carry the fix beyond the fixed observation window.
        x, y = 400+(x-400)*340/extent, 400+(y-400)*340/extent
        overlay.text((x, y), "初猜在图外" if guess else "中心在图外", font=font(16),
                     anchor="mm", fill="#b4fcff" if guess else "#ff7042",
                     stroke_width=2, stroke_fill="#112636")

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
    image.paste(tile, (1280, 85))
    label(1280, 988, f"±{radius:g} km     网格 50 km      {legend}", 19, "#bbced7", width=800)
    draw.rounded_rectangle((1275, 1028, 2105, 1136), 14, fill="#203d50")
    label(1295, 1061, timing, 22, "#64e4cd", True, 790)
    label(1295, 1105, f"{detail}      score {info['score']:.3f} / {info['confidence']}", 20, width=790)


def render(path, t, center, step, report):
    ink, pale, accent = "#112636", "#bbced7", "#64e4cd"
    panel = report.pop("_panel", None)
    dual = panel and report["center_source"] in PANEL_KEYS
    image = Image.new("RGB", (2140 if dual else 1280, 1150), ink)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=22, color="white", bold=False, width=1180):
        f = font(size, bold)
        while f.getlength(text) > width and size > 10:
            size -= 1
            f = font(size, bold)
        draw.text((x, y), text, font=f, fill=color, anchor="lm")

    label(40, 44, "红外增强  /  BD", 32, accent, True)
    ns, ew = ("N" if center[0] >= 0 else "S"), ("E" if center[1] >= 0 else "W")
    label(350, 45, f"{display_time(report['utc'])}     B{report['band']:02}     "
          f"{abs(center[0]):.3f}° {ns}    {abs(center[1]):.3f}° {ew}     "
          f"定心 {CENTER_LABELS[report['center_source']]}", 23, width=880)
    side = 900
    scale = side/(len(t)*step)
    tile = Image.fromarray(bd_gray(t)).convert("RGB").resize((side, side), Image.Resampling.NEAREST)
    overlay = ImageDraw.Draw(tile, "RGBA")
    for lat_line in (True, False):
        base, other = center if lat_line else center[::-1]
        sweep = np.linspace(other-15, other+15, 500)
        for tick in range(round(base)-6, round(base)+7):
            if lat_line and abs(tick) > 90:
                continue
            coords = (tick, sweep) if lat_line else (sweep, tick)
            x, y = local_xy(*coords, *center)
            u, v = 450+x*scale/NMI_KM, 450-y*scale/NMI_KM
            pts = list(zip(u, v))
            for a, b in zip(pts[::2], pts[1::2]):
                if np.hypot(a[0]-450, a[1]-450) > 22:
                    overlay.line([a, b], (90, 210, 245, 115))
            value = tick if lat_line else (tick+180) % 360-180
            suffix = ("N" if value >= 0 else "S") if lat_line else ("E" if value >= 0 else "W")
            text = f"{abs(value)}°{suffix}"
            if lat_line:
                v_left = v[np.argmin(abs(u))]
                if 28 < v_left < side-48:
                    draw.line((54, 85+v_left, 60, 85+v_left), pale)
                    draw.text((50, 85+v_left), text, font=font(15), fill=pale, anchor="rm")
            else:
                u_bottom = u[np.argmin(abs(v-side))]
                if 26 < u_bottom < side-26:
                    draw.line((60+u_bottom, 85+side, 60+u_bottom, 91+side), pale)
                    draw.text((60+u_bottom, 96+side), text, font=font(16), fill=pale, anchor="mt")
    draw_ruler(overlay, report, center, scale)
    cross(overlay, 450, 450)
    end = 20+30*scale
    overlay.rectangle((10, 835, end+15, 892), (8, 25, 38, 210))
    overlay.text((20, 841), "30 nmi", font=font(17), fill="white")
    overlay.line((20, 870, 20, 880, end, 880, end, 870), "white", 3)
    image.paste(tile, (60, 85))
    label(999, 114, "BD 色阶   /   °C", 24, accent, True)
    for i, level in enumerate(LEVELS):
        y = 193+i*91
        for j in range(65):
            gray = GRAY[i] if i < 7 else round(GRAY[i]-(93 if i == 7 else 194)*j/64)
            draw.line((999+j, y-24, 999+j, y+24), (gray,)*3)
        label(1084, y-12, level, 23, bold=True)
        bounds = ["< −80.5", "−80.5 ~ −75.5", "−75.5 ~ −69.5", "−69.5 ~ −63.5",
                  "−63.5 ~ −53.5", "−53.5 ~ −41.5", "−41.5 ~ −30.5", "−30.5 ~ +9.0", "≥ +9.0"]
        label(1084, y+16, bounds[i], 18, pale)
    draw.rounded_rectangle((35, 1028, 1245, 1136), 14, fill="#203d50")
    r = report
    bf = (f"自动 BF {r['auto_bf']:.1f}（未计入）" if "auto_bf" in r
          else "自动 BF 关闭或不适用")
    if "CI" in r:
        dt = "—" if r["DT"] is None else f"{r['DT']:.1f}"
        kind = storm_kind(r)
        if kind == "眼型":
            e, ea = (r.get(k, r["inputs"].get(k)) for k in ("E", "EA"))
            if e is not None and ea is not None:
                kind += f" (E {e:.1f} / EA {ea:+.1f})"
        line1 = (f"{kind}      DT {dt}      MET {r['MET']:.1f}      "
                 f"FT {r['FT']:.1f}      CI {r['CI']:.1f}")
        trend = ("自动 " if r.get("trend_source") == "auto" else "") + r["trend"]
        line2 = (f"1min  {r['wind_1min_kt']} kt        JMA 10min  {r['wind_jma_10min_kt']} kt"
                 f"        Koba {r['mslp_koba_hpa']} hPa"
                 f"        趋势 {trend}  /  {r['rate']}        CI  /  {r['ci_rule']}")
    elif r["pattern"] == "eye":
        line1 = (f"眼型    {r['E_level']} 最窄 {r['widths_nmi'][r['E_level']]:.1f} nmi"
                 f"     E# {r['E']:.1f}     EA {r['EA']:+.1f}     CF {r['CF']:.1f}    {bf}")
        line2 = (f"包围环 {r['ring']}     眼温 {r['eye_c']:+.1f} °C  /  {r['eye_level']}"
                 f"     眼径 {r['major_nmi']:.1f} × {r['minor_nmi']:.1f} nmi"
                 f"     轴比 {r['ratio']:.2f}     查表 EA {r['raw_EA']:+.1f}")
    elif r["pattern"] in ("curved_band", "shear"):
        dt = "—" if r["CF"] is None else f"{r['CF']:.1f}"
        if r["pattern"] == "curved_band":
            line1 = f"曲带型    主带 {r['wraps']:.2f} 圈    冷带修正 {r['cold_bonus']:+.1f}    DT {dt}"
            line2 = "10° 对数螺线拟合" if r["CF"] else "未找到合格主带"
        else:
            d = r["distance_nmi"]
            line1 = f"风切型    DT {dt}"
            line2 = ("90 nmi 内未找到合格深对流" if d is None else
                     f"中心在对流边缘{'内' if d < 0 else '外'} {abs(d):.1f} nmi")
    else:
        level = r["level"]
        line1 = "嵌入中心型    " + (f"{level}  {r['depths_nmi'][level]:.1f} nmi     CF {r['CF']:.1f}"
                                if level else "未达到嵌入门槛")
        line2 = r["prerequisite"] + "    " + bf
    label(60, 1061, line1, 25, accent, True)
    label(60, 1105, line2, 21, pale)
    if dual:
        draw_panel(image, label, report, panel)
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path)
