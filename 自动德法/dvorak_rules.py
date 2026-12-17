"""UTC 顺序分析与可重放的风暴历史。"""
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile

import landmask

WIND = [25, 25, 30, 35, 45, 55, 65, 77, 90, 102, 115, 127, 140, 155, 170]
JMA = [22, 29, 36, 43, 50, 57, 64, 71, 78, 85, 93, 100, 107, 115, 122]
KOBA_MSLP = [1005, 1002, 998, 993, 987, 981, 973, 965, 956, 947, 937, 926, 914, 901, 888]
WINDOW_H = 6.
MAX_GAP_H = 7.5
HYSTERESIS = .3
BF_VALUES = tuple(i / 10 for i in range(1, 11))
HOLD_H = 6.
DECAY = 1 / 12
UP = .5 / 6
DOWN = 1 / 8
EYE_UP = 1.5 / 6
HOUR = timedelta(hours=1)
LAND_ALPHA = 1.5
RECORDS = Path(__file__).resolve().parent / "记录"
GEOMETRY = ("wraps", "distance_nmi", "major_nmi", "minor_nmi", "level", "depths_nmi",
            "E_level", "E", "widths_nmi", "ring", "eye_level", "eye_c", "raw_EA", "EA")


def instant(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def stamp(value):
    return instant(value).isoformat().replace("+00:00", "Z")


def grade(value):
    value = float(value)
    if not (1 <= value <= 8 and abs(value * 10 - round(value * 10)) < 1e-6):
        raise ValueError("T 数须在 1.0–8.0 之间，步长 0.1")
    return round(value, 1)


def table_value(table, ci):
    """Five tenths per official interval, including both endpoints."""
    index, offset = divmod(round(grade(ci) * 10) - 10, 5)
    if not offset:
        return table[index]
    return round(table[index] + offset * (table[index+1] - table[index]) / 5)


def expand_seed(values):
    if len(values) not in (0, 1, 2, 4):
        raise ValueError("--seed 仅接受 0、1、2 或 4 个历史 FT 值")
    values = [grade(value) for value in values]
    if len(values) == 1:
        return values * 4
    if len(values) == 2:
        a, b = values
        # A midpoint tie goes toward the earlier seed.
        steps = round((b - a) * 10)
        return [a, round(a + int(steps / 2) / 10, 1), b, b]
    return values


def seed_history(now, expanded):
    return [dict(utc=stamp((now - hours * HOUR).isoformat()), FT=ft, seeded=True)
            for hours, ft in zip((24, 18, 12, 6), expanded)]


def validate_seed(storm, init, seed):
    if storm and not re.fullmatch(r"[\w-][\w.-]*", storm):
        raise ValueError("风暴 ID 只能包含文字、数字、下划线、点和连字符")
    if seed is None:
        return None
    if not storm:
        raise ValueError("--seed 必须配合 --storm 使用")
    if init:
        raise ValueError("--seed 与 --init 互斥")
    return expand_seed(seed)


def bounded(value):
    return max(1., min(8., value))


def can_cold_start(data):
    return (data.get("pattern") == "eye" and data.get("cold_start_ok", True)
            and not (data.get("init") or data.get("ccc") or data.get("unclear_dt"))
            and (data.get("manual_dt") is not None or data.get("CF") is not None))


def bdo_seed(data):
    if data.get("ccc") or data.get("unclear_dt"):
        raise ValueError("无数字 --seed 不能与 --ccc 或 --unclear-dt 同用")
    value = data.get("manual_dt")
    if value is None:
        if data.get("CF") is None:
            raise ValueError("当前帧无有效客观 BDO CF，请补充 --manual-dt 或给定 --seed 数值")
        value = bounded(data["CF"])
    return [grade(value)] * 4


def match(history, now, hours):
    target = now - hours * HOUR
    near = min(history, key=lambda r: abs(instant(r["utc"]) - target), default=None)
    if near and abs(instant(near["utc"]) - target) <= 1.5 * HOUR:
        return near


def reference(history, now, hours, triggers=None):
    near = match(history, now, hours)
    if near:
        return near
    target = now - hours * HOUR
    for before, after in zip(history, history[1:]):
        left, right = instant(before["utc"]), instant(after["utc"])
        if left < target < right and right - left <= 24 * HOUR:
            fraction = (target - left) / (right - left)
            raw = before["FT"] + fraction * (after["FT"] - before["FT"])
            if triggers is not None:
                triggers.append(f"{hours}h 基准内插")
            return {"FT": bounded(math.floor(raw * 10 + .5) / 10)}


def _row_on_land(row):
    center = row.get("center")
    return bool(center and landmask.is_land(center[0], center[1]))


def _land_path(history, now, on_land, *, land_rule, since=None):
    """Accumulate right-endpoint land exposure once, skipping unlocated seeds."""
    elapsed = timedelta()
    end = now
    for row in reversed(history):
        start = instant(row["utc"])
        if land_rule and not row.get("seeded") and start < end:
            if on_land:
                elapsed += end - (max(start, since) if since else start)
            end, on_land = start, _row_on_land(row)
        yield row, start, elapsed / HOUR
        if since and start <= since and not row.get("seeded"):
            break


def land_hours(history, now, on_land, start_time, *, land_rule=True):
    if not land_rule or start_time >= now:
        return 0.
    path = _land_path(history, now, on_land, land_rule=True, since=start_time)
    return max((hours for _, _, hours in path), default=0.)


def _swing(extreme, falling, value):
    """Follow the peak on the way up and the trough on the way down."""
    change = value - extreme if falling else extreme - value
    if round(change, 10) >= HYSTERESIS:
        return value, not falling
    return (min if falling else max)(extreme, value), falling


def _land_anchor(history, ft, on_land):
    """Return the peak preceding an active Koba decline, including its CI offset."""
    if not history:
        return None
    peak = history[0]
    extreme, decay = peak["FT"], False
    for row in history[1:]:
        # Only land intervals can start decay and only sea intervals can end it.
        # The last ineligible endpoint starts the next eligible interval.
        if _row_on_land(row) == decay:
            extreme = row["FT"]
        else:
            extreme, decay = _swing(extreme, decay, row["FT"])
        if not decay and row["FT"] == extreme:
            peak = row
    if ft is not None and on_land != decay:
        _, decay = _swing(extreme, decay, ft)
    return peak if decay else None


def _land_decay(history, ft=None, on_land=False):
    return _land_anchor(history, ft, on_land) is not None


def _plateau_trend(history, now, ft, last):
    # Reconstruct the whole excursion even if CI has already started to fall.
    start = len(history)
    extreme = last
    for row in reversed(history):
        if row["FT"] >= row.get("CI", last):
            extreme = row["FT"]
            break
        start -= 1
    first_drop = None
    falling = False
    for row in history[start:]:
        extreme, falling = _swing(extreme, falling, row["FT"])
        if falling and first_drop is None:
            first_drop = instant(row["utc"])
    _, falling = _swing(extreme, falling, ft)
    return first_drop or now, falling


def _water_ci(history, now, ft, rule):
    if rule == "beven":
        peak = max([ft] + [r["FT"] for r in history if now - 12*HOUR <= instant(r["utc"]) <= now])
        return min(peak, ft + 1)
    if not history:
        return ft
    prev = history[-1]
    last = prev.get("CI", prev["FT"])
    if ft >= last:
        return ft
    first_drop, falling = _plateau_trend(history, now, ft, last)
    if not falling or now - first_drop <= 12*HOUR:
        return last
    old = match(history, now, 24)
    slow = old and 0 < round(old["FT"] - ft, 1) <= .5
    return min(last, ft + (.5 if slow else 1))


def intensity(history, now, ft, rule, *, on_land=False, land_rule=True):
    water_ci = _water_ci(history, now, ft, rule)
    peak = _land_anchor(history, ft, on_land) if land_rule else None
    if peak is not None:
        prev = history[-1]
        # At entry include the whole confirmed fall, not just the final 0.1 T.
        gap = min(r.get("CI", r["FT"]) - r["FT"] for r in (peak, prev))
        water_ci = min(water_ci, ft + max(0., gap))
    return round(water_ci, 1)


def eye_allowed(history, now):
    prior = [row for row in history if instant(row["utc"]) < now]
    if not any(not row.get("seeded") for row in prior):
        return True
    old = reference(prior, now, 24)
    return (old is not None and old["FT"] >= 2) or any(row["FT"] >= 2.5 for row in prior)


def embc_allowed(history, now, triggers=None):
    prior = reference(history, now, 12)
    if prior is None and history and 12*HOUR < now-instant(history[-1]["utc"]) < 24*HOUR:
        prior = history[-1]
        if triggers is not None and prior["FT"] >= 3.5:
            triggers.append("EMBC 参考最近前序记录")
    return prior is not None and prior["FT"] >= 3.5


def pattern_features(features, selected):
    cf = selected["CF"]
    raw = None if cf is None else round(float(cf + selected.get("auto_bf", 0.)), 1)
    return dict(features, pattern=selected["pattern"], raw_dt=raw,
                has_eye=selected["pattern"] == "eye")


def auto_ccc(current, frames):
    radius = current.get("cdo_radius_nmi", 0)
    if (current.get("pattern") == "eye" or current.get("has_eye")
            or current.get("auto_bf") != 0 or current.get("wraps", 0) >= .5
            or radius < 65 or current.get("cdo_ratio", 0) < .8
            or current.get("symmetry", 0) < .85 or current.get("mg_frac", 0) < .95
            or current.get("cdo_flatness") is None or current["cdo_flatness"] > 5):
        return False
    for age, old, row in reversed(frames):
        if 3 <= age <= 18:
            prior = old.get("cdo_radius_nmi")
            distinct = (old.get("has_eye") or old.get("pattern") == "eye"
                        or old.get("wraps", 0) >= .5 or old.get("auto_bf", 0) > 0)
            buried = distinct and (prior is None or radius >= prior+10)
            expanded = prior is not None and radius >= max(prior+25, prior*1.5)
            if row.get("ccc") or buried or expanded:
                return True
    return False


def _continuous(row):
    return row.get("FT_cont", row["FT"])


def _smooth_dt(history, now, dt):
    """Integrate the piecewise linear clear DT trace over the trailing window."""
    age, value = 0., dt
    total = 0.
    for row in reversed(history):
        if not row.get("dt_clear") or row.get("DT") is None:
            break
        end = (now - instant(row["utc"])) / HOUR
        if end <= age or end - age > MAX_GAP_H:
            break
        stop = min(end, WINDOW_H)
        left = value + (row["DT"] - value) * (stop - age) / (end - age)
        total += (value + left) * (stop - age) / 2
        age, value = stop, left
        if stop == WINDOW_H:
            break
    return total / age if age else dt


def _inertia(history, now, cold):
    if not history:
        return 1., "无基准"
    prev = history[-1]
    elapsed = (now - instant(prev["utc"])) / HOUR
    if cold:
        # Only the part of this interval still inside the hold is free of decay.
        anchor = next((r for r in reversed(history) if r.get("dt_clear", True) or r.get("ccc")), None)
        since = (now - instant((anchor or history[0])["utc"])) / HOUR
        elapsed = min(elapsed, max(0., since - HOLD_H))
    return _continuous(prev) - elapsed * DECAY, "慢衰减" if elapsed else "遮蔽保持"


def _rule8(history, now, target, eye, on_land, land_rule, allow_ri, triggers):
    """Intersect continuous bounds. An earlier RI exemption cannot force a reversal."""
    first = history[0]
    first_day = first["FT"] <= 1.5 and now - instant(first["utc"]) <= 24 * HOUR
    previous = _continuous(history[-1])
    low, high = 1., 8.
    for row, start, inland in _land_path(history, now, on_land, land_rule=land_rule):
        h = (now - start) / HOUR
        if h > 24 and row is not history[-1]:
            break
        base = _continuous(row)
        up = UP * h
        if eye:
            up = min(EYE_UP * h, 1 + h / 8)
        down = min(DOWN * h, .5 + h / 12)
        if first_day:
            up, down = min(up, h / 12), min(down, h / 12)
        down += LAND_ALPHA * inland / 12
        low = max(low, min(previous, base - down))
        high = min(high, max(previous, base + up))
    if first_day and first["FT"] == 1:
        high = min(high, max(previous, 2.5))
    limited = max(low, min(target, high))
    if abs(target - limited) > 1e-9:
        triggers.append(("RI 突破 " if allow_ri else "触发 ") + f"规则 8 [{low:.2f}, {high:.2f}]")
    return target if allow_ri else limited


def _select_pattern(history, now, inputs):
    # Backfills and edits can change both history gates after measurement.
    if "auto_patterns" not in inputs:
        return inputs
    patterns = inputs["auto_patterns"]
    if "eye" in patterns and eye_allowed(history, now):
        choice = "eye"
    elif "embc" in patterns and embc_allowed(history, now):
        choice = "embc"
    else:
        choice = "fallback"
    inputs = inputs.copy()
    inputs.pop("auto_bf", None)
    inputs.pop("cold_start_ok", None)
    selected = patterns[choice]
    for field in GEOMETRY:
        inputs.pop(field, None)
    inputs.update({k: selected[k] for k in ("pattern", "CF", "auto_bf", "cold_start_ok", *GEOMETRY)
                   if k in selected})
    if "structure" in inputs:
        inputs["structure"] = pattern_features(inputs["structure"], selected)
    return inputs


def analyze(history, data):
    now = instant(data["utc"])
    land_rule = not data.get("no_land_rule")
    on_land = land_rule and _row_on_land(data)
    if data.get("init"):
        history = []
    triggers = []
    prev = history[-1] if history else None
    data = _select_pattern(history, now, data)
    current = data.get("structure")
    frames = []
    if current:
        for row in reversed(history):
            age = (now - instant(row["utc"])) / HOUR
            if age > 18:
                break
            features = row.get("inputs", {}).get("structure") or row.get("structure")
            if features and not row.get("seeded"):
                frames.append((age, features, row))
        frames.reverse()
    ccc = bool(data.get("ccc"))
    ccc_source = "manual" if ccc or data.get("no_ccc") else None
    if ccc_source is None and current and auto_ccc(current, frames):
        ccc = True
        ccc_source = "auto"
        triggers.append("自动识别 CCC")
    cf = data.get("CF")
    dt = data.get("manual_dt")
    if data.get("pattern") == "embc" and dt is None and not ccc:
        if not embc_allowed(history, now, triggers):
            cf = None
            triggers.append("EMBC 未启用：12h 前 FT 未达 3.5")
        if current:
            # Keep the measured CF for replay, but compare only the effective CF.
            current = pattern_features(current, dict(data, CF=cf))
            data = dict(data, structure=current)

    pattern = data.get("pattern")
    manual = dt is not None
    bf = data.get("bf")
    if bf not in (None, 0., *BF_VALUES):
        raise ValueError("BF 须在 0.0–1.0 之间，步长 0.1")
    if pattern in ("eye", "embc") and not ccc and not manual and cf is not None and cf >= 4:
        if bf is None:
            bf = data.get("auto_bf", 0.)
            if bf:
                triggers.append(f"自动外带 BF +{bf:.1f}")
    else:
        if bf:
            triggers.append("不符合外带条件，已忽略人工 BF")
        bf = 0.
    if ccc:
        dt = None
    elif manual:
        dt = grade(dt)
    elif cf is not None:
        dt = grade(bounded(cf + bf))

    core = (current or {}).get("core_p10_c")
    cold = core is not None and core <= -75 and current.get("mg_frac", 0) >= .85
    suspect = (prev is not None and not on_land and not manual and not ccc
               and not data.get("unclear_dt") and data.get("center_source") == "initial_guess"
               and cold and prev["FT"] >= 4 and (cf is None or prev["FT"] - cf >= 1))
    if suspect:
        triggers.append("无物理定心且深对流维持，DT 存疑回退")
    clear = dt is not None and not data.get("unclear_dt") and not suspect
    if ccc:
        base = next((row for row in reversed(history) if not row.get("ccc")), None)
        target = _continuous(base) if base else 1.
        source = "CCC 保持"
    elif not clear:
        target, source = _inertia(history, now, cold)
    elif manual or pattern == "eye":
        target, source = dt, "人工 DT" if manual else "眼型直通"
    else:
        target, source = _smooth_dt(history, now, dt), "短窗 DT"
    triggers.append(source)
    target = bounded(target)
    if not ccc:
        if prev:
            target = _rule8(history, now, target, clear and pattern == "eye", on_land,
                            land_rule, data.get("allow_ri"), triggers)
        elif can_cold_start(data):
            triggers.append("BDO 冷启动")
        else:
            target = min(target, 1.5)
            triggers.append("首评 FT ≤ 1.5")
    # Suppress integration drift at ties without quantizing the continuous state.
    ft = bounded(round(round(target, 10), 1))
    rule = data.get("ci_rule", "beven")
    ci = intensity(history, now, ft, rule, on_land=on_land, land_rule=land_rule)
    return dict(utc=stamp(data["utc"]), center=data.get("center"), pattern=data.get("pattern"),
                ccc_source=ccc_source, CF=cf, BF=bf, DT=dt, dt_clear=clear, ccc=ccc,
                ft_source=source, FT_cont=target, FT=ft, CI=ci, ci_rule=rule,
                wind_1min_kt=table_value(WIND, ci), wind_jma_10min_kt=table_value(JMA, ci),
                mslp_koba_hpa=table_value(KOBA_MSLP, ci),
                triggers=triggers, inputs=data)


def _position(center):
    if center is None:
        return "N/A"
    lat, lon = center
    return f"{abs(lat):.2f}{'S' if lat < 0 else 'N'} {abs(lon):.2f}{'W' if lon < 0 else 'E'}"


def _change(report, history):
    now = instant(report["utc"])
    prior = [r for r in history if not r.get("seeded") and instant(r["utc"]) < now]
    if not prior or report.get("init"):
        return "INIT"
    base = prior[0]
    hours = (now-instant(base["utc"]))/HOUR
    if hours >= 24:
        day = match(prior, now, 24)
        if day:
            base, hours = day, 24
    delta = report["FT"]-base["FT"]
    direction = "D" if delta > 0 else "W" if delta < 0 else "S"
    return f"{direction}{delta:+.1f}/{hours:g}HRS"


def format_bulletin(report, history=None):
    r = {**report.get("inputs", {}), **report}
    utc = r["utc"]
    if utc != "LOCAL":
        utc = instant(utc).strftime("%Y-%m-%d %H:%MZ")
    center = r.get("center")
    position = _position(center)
    pattern = r.get("pattern") or "N/A"
    tracking = "CI" in r and r.get("storm")
    header = f"SATFIX {r['storm'] if tracking else 'SINGLE'} {utc}  {position}  "

    def number(value):
        return "N/A" if value is None else f"{value:.1f}"

    cf = number(r.get("CF"))
    dt = number(r.get("DT", r.get("CF")))
    if tracking:
        ci = r["CI"]
        header += f"T{r['FT']:.1f}/{ci:.1f}/{_change(r, history or [])}"
        triggers = "、".join(r.get("triggers", [])) or "无"
        rules = (f"{r.get('ft_source', '历史')}  FT_cont {r.get('FT_cont', r['FT']):.2f}  "
                 f"CI {r.get('ci_rule', '-')}  triggers {triggers}")
        intensity = (f"CI {ci:.1f}  1-min {r.get('wind_1min_kt', table_value(WIND, ci))} kt  "
                     f"JMA 10-min {r.get('wind_jma_10min_kt', table_value(JMA, ci))} kt  "
                     f"Koba MSLP {r.get('mslp_koba_hpa', table_value(KOBA_MSLP, ci))} hPa")
    else:
        header += f"RAW-DT {cf} ({pattern})"
        rules, intensity = "单帧无历史规则", f"仅 RAW-DT {cf}"

    source = r.get("center_source", "initial_guess")
    fix = f"{position}  {source}"
    for key in ("ascat_fix", "mw_fix", "vis_fix"):
        sensor = r.get(key) or {}
        if sensor.get("used"):
            if sensor.get("dt_hours") is not None:
                fix += f"  Δt {sensor['dt_hours']:+.2f} h"
            fix += f"  confidence {sensor.get('confidence', 'N/A')}"
    if center is not None and r.get("input_center") is not None:
        a, b = map(math.radians, center)
        c, d = map(math.radians, r["input_center"])
        h = math.sin((a-c)/2)**2 + math.cos(a)*math.cos(c)*math.sin((b-d)/2)**2
        offset = 2*6371.0088/1.852*math.asin(min(1., math.sqrt(h)))
        fix += f"  较初猜偏移 {offset:.1f} nmi"

    geometry = ""
    if pattern == "curved_band":
        geometry = f" {r['wraps']:.2f} 圈" if r.get("wraps") is not None else ""
    elif pattern == "shear":
        geometry = f" 距边缘 {number(r.get('distance_nmi'))} nmi"
    elif pattern == "eye":
        geometry = f" 眼径 {number(r.get('major_nmi'))} × {number(r.get('minor_nmi'))} nmi"
        level = r.get("E_level")
        width = (r.get("widths_nmi") or {}).get(level)
        if (width is not None and all(r.get(k) is not None for k in
                                      ("E_level", "E", "ring", "eye_level", "eye_c", "EA"))):
            geometry += (f" (E: {level} {width:.1f} nmi = {r['E']:.1f}, "
                         f"EA: {r['ring']}/{r['eye_level']} {r['eye_c']:+.1f}°C = {r['EA']:+.1f}")
            if r.get("raw_EA") is not None and r["raw_EA"] != r["EA"]:
                geometry += f" [查表{r['raw_EA']:+.1f}]"
            geometry += ")"
    elif pattern == "embc":
        level = r.get("level")
        if level:
            geometry = f" {level} 嵌入 {number(r.get('depths_nmi', {}).get(level))} nmi"
    return "\n".join([header, f"FIX: {fix}",
                      f"PATTERN: {pattern}{geometry} → CF {cf} / BF {number(r.get('BF'))} / DT {dt}",
                      f"RULES: {rules}", f"INTENSITY: {intensity}"])


def _wind_summary(period, pairs):
    estimates, tracks = zip(*pairs)
    errors = [estimate - track for estimate, track in pairs]
    n = len(pairs)
    return (f"对照汇总（{n} 帧，{period} kt）：平均偏差 Bias {sum(errors)/n:+.1f} kt，"
            f"平均绝对误差 MAE {sum(map(abs, errors))/n:.1f} kt，"
            f"峰值 德法 {max(estimates):g} vs 路径 {max(tracks):g} kt")


def _timeline(storm, rows):
    frames = []
    comparisons = {}
    for row in rows:
        if row.get("seeded"):
            continue
        inputs = row.get("inputs", {})
        wind = inputs.get("track_wind_kt")
        period = None
        if isinstance(wind, (int, float)) and 0 < wind < math.inf:
            period = "10m" if inputs.get("track_source") == "jma" else "1m"
            comparisons.setdefault(period, [])
        frames.append((row, period, wind))

    header = "| UTC | 中心 | 云型 | FT | CI | Koba (hPa) |"
    divider = "|---|---|---|---:|---:|---:|"
    if comparisons:
        unit = "/".join(comparisons) + " kt"
        header += f" 德法 ({unit}) | 路径 ({unit}) | 偏差 |"
        divider += "---:|---:|---:|"
    lines = [f"# {storm} 追踪记录", "", header, divider]
    blocks = []
    for row, period, wind in frames:
        utc = instant(row["utc"]).strftime("%Y-%m-%d %H:%MZ")
        line = (f"| {utc} | {_position(row.get('center'))} | {row.get('pattern') or '-'} "
                f"| {row['FT']:.1f} | {row['CI']:.1f} | {row['mslp_koba_hpa']} |")
        if comparisons:
            # A resumed archive can contain both averaging periods. Never pool them.
            basis = period or next(iter(comparisons))
            key, table = ("wind_jma_10min_kt", JMA) if basis == "10m" else ("wind_1min_kt", WIND)
            estimate = row.get(key, table_value(table, row["CI"]))
            label = f" ({basis})" if len(comparisons) > 1 else ""
            line += f" {estimate:g}{label} |"
            if period:
                comparisons[period].append((estimate, wind))
                line += f" {wind:g} | {estimate-wind:+g} |"
            else:
                line += " — | — |"
        lines.append(line)
        blocks.extend(["", f"## {utc}", "", "```text", row["bulletin"], "```"])
    for period, pairs in comparisons.items():
        lines.extend(["", _wind_summary(period, pairs)])
    return "\n".join(lines + blocks) + "\n"


def _atomic_write(path, body):
    f = tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                    newline="\n", delete=False)
    try:
        with f:
            f.write(body)
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def load_history(storm, history_file=None, directory=None, *, reset=False):
    if not re.fullmatch(r"[\w-][\w.-]*", storm):
        raise ValueError("风暴 ID 只能包含文字、数字、下划线、点和连字符")
    path = Path(history_file) if history_file else (directory or RECORDS) / (storm + ".json")
    if reset:
        return path, []
    rows = json.loads(path.read_text(encoding="utf-8")) if history_file or path.exists() else []
    return path, rows


def record(storm, data, *, seed=None, dry_run=False, history_file=None, directory=None,
           backfills=(), on_backfill=None, reset_history=False):
    seed = validate_seed(storm, data.get("init"), seed)
    path, rows = load_history(storm, history_file, directory, reset=reset_history)
    keyed = {}
    key = stamp(data["utc"])
    has_other = any(not row.get("seeded") and stamp(row["utc"]) != key for row in rows)
    if seed is not None and has_other:
        raise ValueError("已有其他时次的真实记录，不能使用 --seed")
    auto_eye = seed is None and not has_other and can_cold_start(data)
    cold_start = seed == [] or auto_eye
    if cold_start:
        seed = bdo_seed(data)
    if seed is not None:
        rows = seed_history(instant(key), seed)
    for row in rows:
        row["FT"] = grade(row["FT"])
        if "CI" in row:
            row["CI"] = grade(row["CI"])
        keyed[stamp(row["utc"])] = row
    pending = {stamp(item["utc"]): item for item in backfills}
    for utc, item in pending.items():
        keyed[utc] = {"inputs": dict(item, backfilled=True)}
    keyed[key] = {"inputs": data}
    earliest = min([key, *pending], key=instant)
    result = []
    start = 0
    for utc in sorted(keyed, key=instant):
        if history_file and instant(utc) > instant(key):
            break
        row = keyed[utc]
        if row.get("inputs", {}).get("init"):
            if all(prev.get("seeded") for prev in result[start:]):
                del result[start:]
            start = len(result)
        replay = instant(utc) >= instant(earliest)
        if replay and not row.get("seeded") and "inputs" in row:
            row = analyze(result[start:], row["inputs"])
            if row["inputs"].get("backfilled"):
                row["backfilled"] = True
                row["triggers"].append("自动回补帧")
        elif "CI" not in row or replay:
            land_rule = not row.get("inputs", data).get("no_land_rule")
            row["CI"] = intensity(result[start:], instant(utc), row["FT"],
                                  row.get("ci_rule", data.get("ci_rule", "beven")),
                                  on_land=land_rule and _row_on_land(row), land_rule=land_rule)
        if utc == key:
            current = row
            if cold_start:
                current["triggers"].append("BDO 冷启动")
        if not row.get("seeded"):
            row["mslp_koba_hpa"] = table_value(KOBA_MSLP, row["CI"])
            row["bulletin"] = format_bulletin(dict(row, storm=storm), result[start:])
        result.append(row)
    if not dry_run and not history_file:
        if on_backfill:
            for row in result:
                if stamp(row["utc"]) in pending:
                    on_backfill(row)
        directory = path.parent
        directory.mkdir(parents=True, exist_ok=True)
        body = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        timeline = _timeline(storm, result)
        _atomic_write(path, body + "\n")
        _atomic_write(directory / f"{storm}_报文.md", timeline)
    return current
