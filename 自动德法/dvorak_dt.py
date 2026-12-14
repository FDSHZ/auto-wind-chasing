"""Single-frame BD diagnostics. Arrays have north at the top and odd side length."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hsd_inputs as hsd

EARTH_KM = 6371.0088
NMI_KM = 1.852
LEVELS = ("CDG", "CMG", "W", "B", "LG", "MG", "DG", "OW", "WMG")
CUTS = np.array([-80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 9.])
GRAY = [85, 135, 255, 0, 160, 110, 60, 202, 242]
EYE = {"CMG": (30, 6.5), "W": (30, 6), "B": (30, 5.5), "LG": (24, 5),
       "MG": (24, 4.5), "DG": (18, 4.5), "OW": (18, 4)}
EMBC = {"W": (36, 5), "B": (36, 5), "LG": (30, 4.5), "MG": (30, 4),
        "DG": (24, 4), "OW": (24, 3.5)}
# Columns run from WMG to W.
EA = {"OW": (0, -.5), "DG": (0, 0, -.5), "MG": (0, 0, -.5, -.5),
      "LG": (.5, 0, 0, -.5, -.5), "B": (1, .5, 0, 0, -.5, -.5),
      "W": (1, .5, .5, 0, 0, -1, -1), "CMG": (1, .5, .5, 0, 0, -.5, -1)}
ANGLE = np.deg2rad(np.arange(360))
COS, SIN = np.cos(ANGLE), np.sin(ANGLE)


def local_xy(lat, lon, center_lat, center_lon):
    p, p0 = np.radians(lat), np.radians(center_lat)
    d = np.radians((np.asarray(lon)-center_lon+180) % 360 - 180)
    east = np.cos(p)*np.sin(d)
    north = np.cos(p0)*np.sin(p) - np.sin(p0)*np.cos(p)*np.cos(d)
    up = np.sin(p0)*np.sin(p) + np.cos(p0)*np.cos(p)*np.cos(d)
    length = np.hypot(east, north)
    angle = np.arctan2(length, up)
    scale = np.divide(angle, length, out=np.ones_like(angle), where=length > 1e-12)
    scale = EARTH_KM*np.where(angle < np.pi-1e-9, scale, np.nan)
    return east*scale, north*scale


def xy_to_latlon(x_km, y_km, center_lat, center_lon):
    p = np.radians(center_lat)
    a = np.hypot(x_km, y_km)/EARTH_KM
    s = np.sinc(a/np.pi)/EARTH_KM
    lat = np.arcsin(np.clip(np.cos(a)*np.sin(p)+y_km*s*np.cos(p), -1, 1))
    lon = np.arctan2(x_km*s, np.cos(a)*np.cos(p)-y_km*s*np.sin(p))
    return np.degrees(lat), (center_lon+np.degrees(lon)+180) % 360 - 180


def bd_gray(t):
    t = np.asarray(t)
    value = np.take(GRAY, np.searchsorted(CUTS, t, side="right"))
    value = np.where(t >= -30.5, 202-93*(t+30.5)/39.5, value)
    value = np.where(t >= 9, np.maximum(48, 242-194*(t-9)/21), value)
    return np.rint(np.where(np.isfinite(t), value, 32)).astype("uint8")


def rays(t, center, step, radius):
    # Half-step samples put run endpoints at multiples of dr.
    dr = step/2
    r = (np.arange(int(radius/dr))+.5)/2
    row = np.rint(center[0]-SIN[:, None]*r).astype(int)
    col = np.rint(center[1]+COS[:, None]*r).astype(int)
    valid = (row >= 0) & (row < len(t)) & (col >= 0) & (col < t.shape[1])
    a = t[row.clip(0, len(t)-1), col.clip(0, t.shape[1]-1)]
    return np.where(valid, a, np.nan), dr


def find_eye(t, step, search=45, core=90):
    mid = np.array(t.shape)//2
    half = min(int(search/step), min(mid))
    y, x = mid-half
    window = t[y:y+2*half+1, x:x+2*half+1]
    candidates = []
    # Reject components open to the search perimeter, including warm ocean.
    # Group OW and WMG together so isolated hot pixels do not shift the eye.
    for threshold in (-30.5, 9, -41.5, -53.5, -63.5, -69.5):
        warm = np.isfinite(window) & (window >= threshold)
        mask = Image.fromarray(warm.astype("uint8")).copy()
        for i, j in zip(*np.nonzero(warm)):
            if mask.getpixel((int(j), int(i))) != 1:
                continue
            ImageDraw.floodfill(mask, (int(j), int(i)), 2)
            rows, cols = np.nonzero(np.asarray(mask) == 2)
            ImageDraw.floodfill(mask, (int(j), int(i)), 0)
            if min(rows.min(), cols.min()) == 0 or max(rows.max(), cols.max()) == 2*half:
                continue
            # Flood only the exterior, leaving the eye and enclosed holes.
            disk = np.zeros((window.shape[0]+2, window.shape[1]+2), dtype="uint8")
            disk[rows+1, cols+1] = 1
            exterior = Image.fromarray(disk).copy()
            ImageDraw.floodfill(exterior, (0, 0), 2)
            dy, dx = np.nonzero(np.asarray(exterior)[1:-1, 1:-1] != 2)
            center = (y+dy.mean(), x+dx.mean())
            polar, _ = rays(t, center, step, core)
            if closed_run(polar < min(-53.5, threshold)) is not None:
                candidates.append((window[rows, cols].max(), len(dy), center))
        if candidates:
            return max(candidates)[2]
    return None


def closed_run(mask, floor=None, *, with_inner=False):
    """Track radial runs that overlap across adjacent azimuths, including 359→0."""
    if not mask.any(axis=1).all():
        return None
    edges = np.diff(mask.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    az, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]
    # A run through the origin can only contribute thickness beyond an
    # established eye floor. It cannot define a new eye boundary.
    independent = starts > 0
    if floor is not None:
        starts = np.where(independent, starts, floor[az])
    valid = (starts > 0) & (ends > starts)
    az, starts, ends, independent = (a[valid] for a in (az, starts, ends, independent))
    offsets = np.searchsorted(az, np.arange(361))
    # Start on the ray with fewest possible runs.
    pivot = np.argmin(np.diff(offsets))
    best = inner = None
    best_width = 0
    for seed in range(offsets[pivot], offsets[pivot+1]):
        paths = {seed: ends[seed]-starts[seed]}
        # Runs can split and rejoin even for one seed. Track the innermost
        # independent predecessor separately from the widest path.
        near = {seed: seed} if independent[seed] and inner is None and with_inner else {}
        wide_parents, near_parents = [], []
        for k in range(1, 360):
            a = (pivot+k) % 360
            links = {}
            outward = {}
            inward = {}
            for idx in range(offsets[a], offsets[a+1]):
                options = [(width, prev) for prev, width in paths.items()
                           if starts[idx] < ends[prev] and ends[idx] > starts[prev]]
                if options:
                    width, prev = max(options)
                    links[idx] = min(width, ends[idx]-starts[idx])
                    outward[idx] = prev
                    if near and independent[idx]:
                        closest = min((p for _, p in options if p in near), default=None)
                        if closest is not None:
                            inward[idx] = closest
            if not links:
                break
            wide_parents.append(outward)
            near_parents.append(inward)
            near = inward
            paths = links
        else:
            closed = [(width, idx) for idx, width in paths.items()
                      if starts[seed] < ends[idx] and ends[seed] > starts[idx]]
            if closed:
                def trace(last, parents):
                    chosen = np.empty(360, dtype=int)
                    for k in range(359, 0, -1):
                        chosen[(pivot+k) % 360] = last
                        last = parents[k-1][last]
                    chosen[pivot] = seed
                    return chosen

                width, idx = max(closed)
                if width > best_width:
                    best_width = width
                    chosen = trace(idx, wide_parents)
                    best = starts[chosen], ends[chosen]
                closest = min((i for _, i in closed if i in near), default=None)
                if closest is not None:
                    inner = starts[trace(closest, near_parents)]
    if best is None or not with_inner:
        return best
    return (*best, inner)


def diameters(inner):
    # Feret diameters, invariant to a displaced measurement origin.
    spans = np.ptp(np.outer(COS[:180], inner*COS) + np.outer(SIN[:180], inner*SIN), axis=1)
    return float(spans.max()), float(spans.min())


def eye_number(widths):
    for level, (minimum, number) in EYE.items():
        if widths.get(level, 0) >= minimum:
            return level, number
    return None, None


def eye(t, step, center=None):
    if center is None:
        center = np.array(t.shape)//2
    polar, dr = rays(t, center, step, min(t.shape)*step/2)
    widths = {}
    lower_bounds = []
    boundaries = {}
    floor = None
    for level in EYE:
        cut = CUTS[LEVELS.index(level)]
        run = closed_run(polar < cut, floor, with_inner=True)
        widths[level] = 0.
        if run is None:
            continue
        start, end, inner = run
        if inner is not None:
            floor = inner
            boundaries[level] = inner*dr
        width = end-start
        widths[level] = float(width.min()*dr)
        if np.all(end[width == width.min()] == polar.shape[1]):
            lower_bounds.append(level)
    e_level, number = eye_number(widths)
    if not boundaries or number is None:
        return None
    y, x = np.indices(t.shape)
    x, y = x-center[1], center[0]-y
    az = np.rint(np.degrees(np.arctan2(y, x))).astype(int) % 360
    radius = np.hypot(x, y)*step
    best = None
    # Coldest first, so equal adjusted scores retain the colder ring.
    for ring, inner in boundaries.items():
        inside = t[radius < inner[az]]
        if not np.isfinite(inside).any():
            continue
        peak = float(np.nanmax(inside))
        column = int(np.searchsorted(CUTS, peak, side="right"))
        if 8-column >= len(EA[ring]):
            continue
        raw = EA[ring][8-column]
        major, minor = diameters(inner)
        narrow = minor/major < 2/3
        adjusted = min(0, raw) if major > 45 or narrow else raw
        if narrow and number > 4.5 and adjusted >= 0:
            adjusted -= .5
        if best is None or adjusted > best["EA"]:
            best = dict(pattern="eye", E_level=e_level, E=number, widths_nmi=widths,
                        width_lower_bounds=lower_bounds,
                        ring=ring, eye_c=peak, eye_level=LEVELS[column], raw_EA=raw,
                        major_nmi=major, minor_nmi=minor, ratio=minor/major,
                        EA=adjusted, CF=number+adjusted)
    return best


def embc(t, step):
    mid = np.array(t.shape)//2
    y, x = np.indices(t.shape)
    # Shortest distance to a non-member pixel's near edge. A straight
    # segment to the nearest such point is entirely in the CSC component.
    distance = np.hypot(np.maximum(abs(y-mid[0])-.5, 0),
                        np.maximum(abs(x-mid[1])-.5, 0))*step
    limit = (min(mid)+.5)*step
    depths = {}
    selected = cf = None
    for level, (minimum, value) in EMBC.items():
        cold = t < CUTS[LEVELS.index(level)]
        depth = float(distance[~cold].min(initial=limit)) if cold[tuple(mid)] else 0.
        depths[level] = depth
        if selected is None and depth >= minimum:
            selected, cf = level, value
    return dict(pattern="embc", depths_nmi=depths, level=selected, CF=cf,
                prerequisite="需满足 12h 前 FT ≥ 3.5，未核验")

def grid(center, radius, step):
    axis = np.arange(-round(radius/step), round(radius/step)+1)*step*NMI_KM
    return xy_to_latlon(axis[None, :], -axis[:, None], *center)


def font(size, bold=False):
    weight = "Medium" if bold else "Light"
    for name, index in [(f"/System/Library/Fonts/STHeiti {weight}.ttc", 1),
                        ("/System/Library/Fonts/PingFang.ttc", 0), ("msyh.ttc", 0)]:
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render(path, t, center, step, report):
    ink, pale, accent = "#112636", "#bbced7", "#64e4cd"
    image = Image.new("RGB", (1280, 1150), ink)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=22, color="white", bold=False, width=1180):
        f = font(size, bold)
        while f.getlength(text) > width and size > 10:
            size -= 1
            f = font(size, bold)
        draw.text((x, y), text, font=f, fill=color, anchor="lm")

    label(40, 44, "红外增强  /  BD", 32, accent, True)
    ns, ew = ("N" if center[0] >= 0 else "S"), ("E" if center[1] >= 0 else "W")
    label(350, 45, f"{report['utc']}   UTC     B{report['band']:02}     "
          f"{abs(center[0]):.3f}° {ns}    {abs(center[1]):.3f}° {ew}", 23, width=880)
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
    for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
        overlay.line((450+dx*9, 450+dy*9, 450+dx*19, 450+dy*19), "#ff7042", 3)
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
    if r["pattern"] == "eye":
        line1 = (f"眼型    {r['E_level']} 最窄 {r['widths_nmi'][r['E_level']]:.1f} nmi"
                 f"     E# {r['E']:.1f}     EA {r['EA']:+.1f}     CF {r['CF']:.1f}    （未计外带 BF）")
        line2 = (f"包围环 {r['ring']}     眼温 {r['eye_c']:+.1f} °C  /  {r['eye_level']}"
                 f"     眼径 {r['major_nmi']:.1f} × {r['minor_nmi']:.1f} nmi"
                 f"     轴比 {r['ratio']:.2f}     查表 EA {r['raw_EA']:+.1f}")
    else:
        level = r["level"]
        line1 = "嵌入中心型    " + (f"{level}  {r['depths_nmi'][level]:.1f} nmi     CF {r['CF']:.1f}"
                                if level else "未达到嵌入门槛")
        line2 = r["prerequisite"] + "    未计外带 BF"
    label(60, 1061, line1, 25, accent, True)
    label(60, 1105, line2, 21, pale)
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path)


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utc", default="latest")
    parser.add_argument("--center", nargs=2, type=float, required=True)
    parser.add_argument("--band", type=int, choices=range(7, 17), default=13)
    parser.add_argument("--local", "--files", type=Path, nargs="+")
    parser.add_argument("--cache", type=Path, default=base / "缓存")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pattern", choices=["auto", "eye", "embc"], default="auto")
    parser.add_argument("--no-auto-eye", action="store_true")
    parser.add_argument("--search", type=float, default=45, help="搜眼半宽 nmi")
    args = parser.parse_args()
    if not (-90 <= args.center[0] <= 90 and -180 <= args.center[1] <= 180 and 0 <= args.search <= 100):
        parser.error("请检查经纬度及搜眼范围 (0–100 nmi)")
    center = args.center
    step, radius = .5, 150
    auto = not args.no_auto_eye and args.pattern != "embc" and args.search > 0
    if args.local:
        paths = args.local
        utc = "LOCAL" if args.utc == "latest" else args.utc
    else:
        extent = radius + (args.search if auto else 0)
        segments = hsd.required_segments(*grid(center, extent, 1))
        time, paths = hsd.download(args.utc, args.band, segments, args.cache)
        utc = time.strftime("%Y-%m-%d %H:%M")
    frames = []
    for i, path in enumerate(paths):
        try:
            frames.append(hsd.read_hsd(path))
        except (OSError, EOFError, ValueError, struct.error):
            if args.local:
                raise
            # A pre-existing cache entry may have been truncated externally.
            hsd.fetch(hsd.segment_url(time, args.band, segments[i]), args.cache, refresh=True)
            frames.append(hsd.read_hsd(path))
    bands = {m["band_num"] for m, _ in frames}
    if len(bands) != 1:
        parser.error("不能混合通道")
    band = bands.pop()
    t = hsd.sample(frames, *grid(center, radius, step))
    if not np.isfinite(t).any():
        parser.error("窗口没有有效亮温")
    report = None
    if args.pattern != "embc":
        if auto:
            point = find_eye(t, step, args.search)
            if point is not None:
                dy, dx = (point-np.array(t.shape)//2)*step*NMI_KM
                center = xy_to_latlon(dx, -dy, *args.center)
                t = hsd.sample(frames, *grid(center, radius, step))
                report = eye(t, step)
        else:
            report = eye(t, step)
    if report is None:
        if args.pattern == "eye":
            parser.error("未找到合格闭合眼")
        if center is not args.center:
            center = args.center
            t = hsd.sample(frames, *grid(center, radius, step))
        report = embc(t, step)
    stamp = utc.replace(":", "").replace(" ", "_").replace("-", "")
    path = args.output or base / "出图/测试" / f"{stamp}_B{band:02}_BD.png"
    report.update(utc=utc, band=band, input_center=args.center, center=center,
                  min_c=float(np.nanmin(t)), note="未计外带 BF", png=str(path),
                  segments=[str(p) for p in paths])
    render(path, t, center, step, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
