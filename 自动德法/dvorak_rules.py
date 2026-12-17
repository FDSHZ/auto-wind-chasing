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
RATES = {"slow": .5, "normal": 1., "rapid": 1.5}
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
    if not (1 <= value <= 8 and (value * 2).is_integer()):
        raise ValueError("T 数须在 1.0–8.0 之间，步长 0.5")
    return value


def expand_seed(values):
    if len(values) not in (0, 1, 2, 4):
        raise ValueError("--seed 仅接受 0、1、2 或 4 个历史 FT 值")
    values = [grade(value) for value in values]
    if len(values) == 1:
        return values * 4
    if len(values) == 2:
        a, b = values
        return [a, a + int(b - a) / 2, b, b]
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
            return {"FT": bounded(math.floor(raw * 2 + .5) / 2)}


def rate_for(history, trend):
    if trend != "S" and len(history) >= 2:
        changes = []
        for row in history[-2:]:
            old = reference(history, instant(row["utc"]), 24)
            if not old:
                return "normal"
            changes.append((row["FT"] - old["FT"]) * (1 if trend == "D" else -1))
        if min(changes) > 1:
            return "rapid"
        if all(0 < d < 1 for d in changes):
            return "slow"
    return "normal"


def advance(row, until):
    hours = (until - instant(row["utc"])) / HOUR
    delta = {"S": 0, "D": 1, "W": -1}[row.get("trend", "D")]
    steps = math.floor(hours * RATES[row.get("rate", "normal")] / 12 + .5)
    return bounded(row["FT"] + delta * steps / 2)


def _row_on_land(row):
    center = row.get("center")
    return bool(center and landmask.is_land(center[0], center[1]))


def land_hours(history, now, on_land, start_time, *, land_rule=True):
    """按右端点计时。种子不提供定位，首个实测点之前不计时。"""
    if not land_rule or start_time >= now:
        return 0.0
    elapsed = timedelta()
    end = now
    for row in reversed(history):
        if row.get("seeded"):
            continue
        start = instant(row["utc"])
        if start >= end:
            continue
        if on_land:
            elapsed += end - max(start, start_time)
        if start <= start_time:
            break
        end, on_land = start, _row_on_land(row)
    return elapsed / HOUR


def _land_decay(history, ft=None, on_land=False):
    # The most recent land drop or sea rebound determines the state.
    for row in reversed(history):
        if ft is not None:
            if on_land and ft < row["FT"]:
                return True
            if not on_land and ft > row["FT"]:
                return False
        ft, on_land = row["FT"], _row_on_land(row)
    return False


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
    if ft > prev["FT"]:
        return last
    # A rebound below the CI plateau does not restart the hold.
    first_drop = now
    for row in reversed(history):
        if row["FT"] >= last:
            break
        first_drop = instant(row["utc"])
    if now - first_drop <= 12*HOUR:
        return last
    old = match(history, now, 24)
    return min(last, ft + (.5 if old and old["FT"] - ft == .5 else 1))


def intensity(history, now, ft, rule, *, on_land=False, land_rule=True):
    water_ci = _water_ci(history, now, ft, rule)
    if land_rule and history and _land_decay(history, ft, on_land):
        prev = history[-1]
        prev_ci = prev.get("CI", prev["FT"])
        return min(water_ci, bounded(max(ft, prev_ci + ft - prev["FT"])))
    return water_ci


def _rule8_refs(history, now, first_day):
    """固定窗优先，其余时次从近到远。对齐只影响海面变幅，不改变实际计时。"""
    windows = {6: .5 if first_day else 1., 12: 1.5, 18: 2., 24: 2.5}
    nearest = {}
    outside = []
    for ref in reversed(history):
        elapsed = now - instant(ref["utc"])
        gap = elapsed / HOUR
        if gap > 25.5:
            break
        hours = round(gap / 6) * 6
        if hours in windows and abs(gap - hours) <= 1.5:
            distance = abs(elapsed - hours * HOUR)
            # Scan backwards, so ties go to the earlier row as in match().
            if hours not in nearest or distance <= nearest[hours][0]:
                nearest[hours] = distance, ref
            continue
        if gap <= 0:
            continue
        width = .5 + gap / 12
        if first_day and gap < 12:
            width = .5 + max(0, gap - 6) / 6
        outside.append((ref, f"{gap:.1f}h", width, 2))
    for hours, (_, ref) in nearest.items():
        yield ref, f"{hours}h", windows[hours], 1
    yield from outside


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
    raw = None if cf is None else float(cf + selected.get("auto_bf", 0.))
    return dict(features, pattern=selected["pattern"], raw_dt=raw,
                has_eye=selected["pattern"] == "eye")


def trend_baseline(frames):
    # Frames are ordered from oldest to newest. Never substitute constrained FT.
    for age, features, _ in frames:
        if age == 24:
            return features
    for (a, left, _), (b, right, _) in zip(frames, frames[1:]):
        if a > 24 > b and a-b <= 24:
            f = (a-24)/(a-b)
            return {k: left[k]*(1-f) + right[k]*f
                    for k in ("raw_dt", "core_p10_c", "mg_frac", "symmetry")
                    if left.get(k) is not None and right.get(k) is not None}
    return next((s for age, s, _ in frames if 5.5 <= age <= 25.5), None)


def auto_trend(current, frames, *, ignore_raw=False):
    base = trend_baseline(frames)
    if not base:
        return None
    if (current.get("raw_dt") is None and current.get("mg_frac", 1) < .05
            and current.get("dg_frac", 1) < .10
            and ((not ignore_raw and base.get("raw_dt") is not None and base["raw_dt"] >= 2)
                 or base.get("mg_frac", 0) >= .2)):
        return "W"

    def change(old, key):
        if ignore_raw and key == "raw_dt":
            return 0.
        if current.get(key) is None or old.get(key) is None:
            return 0.
        return current[key] - old[key]

    def clip(value):
        return max(-1., min(1., value))

    # Cap each supporting signal so a cold pulse alone cannot change trend.
    net = change(base, "raw_dt")
    score = (net - .35*clip(change(base, "core_p10_c")/10)
             + .35*clip(change(base, "mg_frac")/.3)
             + .2*clip(change(base, "symmetry")/.3))
    # Require independent confirmation of a recent reversal.
    for age, old, _ in reversed(frames):
        if not 5.5 <= age <= 12.5:
            continue
        delta = change(old, "raw_dt")
        eye_change = int(current.get("has_eye", current.get("pattern") == "eye")) - int(
            old.get("has_eye", old.get("pattern") == "eye"))
        cooling = -change(old, "core_p10_c")
        if abs(delta) >= .75 and (delta*eye_change > 0 or
                                  cooling*math.copysign(1, delta) >= 6):
            # A reversal that only undoes an earlier move is a pause on
            # the daily scale. Avoid extrapolating it for a full day.
            if net*delta <= 0:
                return "S"
            return "D" if delta > 0 else "W"
    return "D" if score >= .65 else "W" if score <= -.65 else "S"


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


def analyze(history, data):
    now = instant(data["utc"])
    land_rule = not data.get("no_land_rule")
    on_land = land_rule and _row_on_land(data)
    if data.get("init"):
        history = []
    triggers = []
    prev = history[-1] if history else None
    old = reference(history, now, 24, triggers)
    age = (now - instant(history[0]["utc"])) / HOUR if history else 0
    first_day = not prev or (age <= 24 and history[0]["FT"] <= 1.5)
    current = data.get("structure")
    frames = []
    if current:
        for row in history:
            features = row.get("inputs", {}).get("structure") or row.get("structure")
            if features and not row.get("seeded"):
                frames.append(((now-instant(row["utc"]))/HOUR, features, row))
    pattern_triggers = []
    ccc = bool(data.get("ccc"))
    ccc_source = "manual" if ccc or data.get("no_ccc") else None
    if ccc_source is None and current and auto_ccc(current, frames):
        ccc = True
        ccc_source = "auto"
        pattern_triggers.append("自动识别 CCC")
    cf = data.get("CF")
    dt = data.get("manual_dt")
    if data.get("pattern") == "embc" and dt is None and not ccc:
        if not embc_allowed(history, now, pattern_triggers):
            cf = None
            pattern_triggers.append("EMBC 未启用：12h 前 FT 未达 3.5")
        if current:
            # Keep the measured CF for replay, but compare only the effective CF.
            current = pattern_features(current, dict(data, CF=cf))
            data = dict(data, structure=current)

    def forecast(trend):
        rate = data.get("rate") or rate_for(history, trend)
        if not prev:
            met = 1.
        elif old:
            met = bounded(old["FT"] + {"D": 1, "W": -1, "S": 0}[trend] * RATES[rate])
        elif age < 24:
            met = advance(dict(history[0], trend=trend, rate=rate), now)
        else:
            met = prev["FT"]
        return rate, met

    trend = data.get("trend")
    trend_source = "manual"
    if trend is None:
        trend = auto_trend(current, frames)
        trend_source = "auto" if trend else "default"
        trend = trend or ("D" if first_day else "S")
    rate, met = forecast(trend)
    suspect = False
    if (prev and not on_land and dt is None and not ccc and not data.get("unclear_dt")
            and data.get("center_source") == "initial_guess" and current
            and current.get("mg_frac", 0) >= .85
            and current.get("core_p10_c") is not None and current["core_p10_c"] <= -75):
        # A spurious W can lower MET enough to hide the drop. Test the
        # structure-only forecast before accepting that weakening signal.
        candidate = trend
        if trend_source == "auto" and trend == "W":
            candidate = auto_trend(current, frames, ignore_raw=True)
        candidate_rate, baseline = forecast(candidate)
        mature = baseline >= 4 or any(ref and ref["FT"] >= 4 for ref in
                                      (old, reference(history, now, 18), reference(history, now, 12)))
        if mature and (cf is None or baseline - cf >= 1):
            suspect = True
            trend, rate, met = candidate, candidate_rate, baseline

    bf = data.get("bf") or 0.
    if bf not in (0., .5, 1.):
        raise ValueError("BF 仅支持 0.5 或 1.0")
    if data.get("pattern") in ("curved_band", "shear"):
        if bf:
            pattern_triggers.append("曲带型和风切型不计外带 BF，已忽略人工 BF")
        bf = 0.
    elif (data.get("bf") is None and data.get("pattern") in ("eye", "embc")
          and not ccc and dt is None and cf is not None and 4 <= cf < met
          and data.get("auto_bf", 0) > 0):
        bf = min(data["auto_bf"], met-cf)
        pattern_triggers.append(f"自动外带 BF +{bf:.1f}")
    elif bf and (ccc or cf is None or cf < 4 or cf >= met):
        pattern_triggers.append("BF 未计入，须非 CCC 且 4.0 ≤ CF < MET")
        bf = 0.
    elif bf and cf + bf > met:
        bf = min(bf, met - cf)
        pattern_triggers.append("BF 截断至 CF + BF = MET")
    if dt is None and cf is not None:
        dt = bounded(cf + bf)
    pt = data.get("pt")
    if pt is not None:
        pt = grade(pt)
    if dt is not None:
        dt = grade(dt)
    clear = dt is not None and not data.get("unclear_dt") and not ccc and not suspect
    # Rule 8 can leave FT far above a rebounding DT. Compare after BF:
    # even rapid W gives MET >= old FT - 1.5 >= DT, so BF still fits.
    if (clear and old and data.get("trend") is None
            and data.get("manual_dt") is None and cf is not None):
        lag = old["FT"] - dt
        if lag >= 1.5 and trend != "W":
            trend, trend_source = "W", "auto"
            rate, met = forecast(trend)
        elif 1. <= lag < 1.5 and trend == "D":
            trend, trend_source = "S", "auto"
            rate, met = forecast(trend)
    if trend_source == "auto":
        triggers.append("自动趋势 " + trend)
    if prev and not old and age >= 24:
        triggers.append("缺少 24h 记录，MET 暂取前次 FT")
    if suspect:
        triggers.append("无物理定心且深对流维持，DT 存疑回退")
    triggers.extend(pattern_triggers)

    if ccc:
        dt = pt = None
        base = next((row for row in reversed(history) if not row.get("ccc")), None)
        if base and base["FT"] <= 3.0:
            ft = advance(base, min(now, instant(base["utc"]) + 12 * HOUR))
            triggers.append("CCC 沿前期趋势至 12h 后持平")
        else:
            ft = base["FT"] if base else 1.
            triggers.append("CCC 保持")
    else:
        if clear:
            ft, source = dt, "DT"
        elif pt is not None and pt != met:
            ft, source = pt, "PT"
        else:
            ft, source = met, "MET"
        triggers.append("初选 " + source)
        if (not prev and clear and data.get("pattern") == "eye" and not data.get("init")
                and data.get("cold_start_ok", True)):
            met = ft = dt
            triggers.append("BDO 冷启动")
        elif not prev:
            ft = min(ft, 1.5)
            triggers.append("首评 FT ≤ 1.5")
            if current and current.get("raw_dt") is not None and current["raw_dt"] > ft:
                # Keep measured CF/DT for display, but align trend baseline with the capped FT.
                current = dict(current, raw_dt=ft)
                data = dict(data, structure=current)
        else:
            limits = []
            for ref, period, up_w, precision in _rule8_refs(history, now, first_day):
                h_land = land_hours(history, now, on_land, instant(ref["utc"]), land_rule=land_rule)
                dn_w = up_w + LAND_ALPHA * h_land / 12
                if dn_w > up_w:
                    label = f"{period} -{dn_w:.2f}/+{up_w:.{precision}f}"
                else:
                    label = f"{period} ±{up_w:.{precision}f}"
                limits.append((label, ref["FT"]-dn_w, ref["FT"]+up_w))
            if age <= 24 and history[0]["FT"] == 1:
                limits.append(("首日 T1.0 上限", 1., 2.5))
            low = max((x[1] for x in limits), default=1.)
            high = min((x[2] for x in limits), default=8.)
            h_land_24 = land_hours(history, now, on_land, now - 24 * HOUR, land_rule=land_rule)
            met_lo = met - 1.0 - LAND_ALPHA * h_land_24 / 12
            if land_rule and ft <= prev["FT"] and (on_land or _land_decay(history)):
                met_lo = min(met_lo, prev["FT"])
            met_label = "MET ±1.0" if met_lo == met-1 else f"MET -{met-met_lo:.2f}/+1.0"
            limits.append((met_label, met_lo, met+1))
            ri = data.get("allow_ri")
            for label, lo, hi in limits:
                if not lo <= ft <= hi:
                    triggers.append(("RI 突破 " if ri else "触发 ") + label)
            if not ri:
                low_step = math.ceil(low * 2 - 1e-9) / 2
                high_step = math.floor(high * 2 + 1e-9) / 2
                if low_step > high_step:
                    raise ValueError("规则 8 交集为空，请复核历史与趋势")
                if high_step < met_lo or low_step > met+1:
                    triggers.append("规则 8 速率约束优先于 " + met_label)
                # Land hours can put the MET floor between two legal half grades.
                ft = max(math.ceil(met_lo * 2 - 1e-9) / 2, min(ft, met+1))
                ft = max(low_step, min(ft, high_step))
    rule = data.get("ci_rule", "beven")
    ci = intensity(history, now, ft, rule, on_land=on_land, land_rule=land_rule)
    index = int(ci*2)-2
    return dict(utc=stamp(data["utc"]), center=data.get("center"), pattern=data.get("pattern"),
                trend_source=trend_source, ccc_source=ccc_source,
                CF=cf, BF=bf, DT=dt, dt_clear=clear, ccc=ccc, trend=trend, rate=rate,
                MET=met, PT=pt, FT=ft, CI=ci, ci_rule=rule, wind_1min_kt=WIND[index],
                wind_jma_10min_kt=JMA[index], mslp_koba_hpa=KOBA_MSLP[index],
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
    trend = "D" if delta > 0 else "W" if delta < 0 else "S"
    return f"{trend}{delta:+.1f}/{hours:g}HRS"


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
        index = int(ci*2)-2
        header += f"T{r['FT']:.1f}/{ci:.1f}/{_change(r, history or [])}"
        triggers = "、".join(r.get("triggers", [])) or "无"
        rules = (f"MET {number(r.get('MET'))}  {r.get('trend', '-')}/{r.get('rate', '-')}  "
                 f"CI {r.get('ci_rule', '-')}  triggers {triggers}")
        intensity = (f"CI {ci:.1f}  1-min {r.get('wind_1min_kt', WIND[index])} kt  "
                     f"JMA 10-min {r.get('wind_jma_10min_kt', JMA[index])} kt  "
                     f"Koba MSLP {r.get('mslp_koba_hpa', KOBA_MSLP[index])} hPa")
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
            estimate = row.get(key, table[int(row["CI"]*2)-2])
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
    auto_eye = (seed is None and not has_other and data.get("pattern") == "eye"
                and data.get("cold_start_ok", True)
                and not (data.get("init") or data.get("ccc") or data.get("unclear_dt"))
                and (data.get("manual_dt") is not None or data.get("CF") is not None))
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
            inputs = row["inputs"]
            # Backfills and edits can change both history gates after measurement.
            if "auto_patterns" in inputs:
                patterns = inputs["auto_patterns"]
                history = result[start:]
                if "eye" in patterns and eye_allowed(history, instant(utc)):
                    choice = "eye"
                elif "embc" in patterns and embc_allowed(history, instant(utc)):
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
            row = analyze(result[start:], inputs)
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
            row["mslp_koba_hpa"] = KOBA_MSLP[int(row["CI"]*2)-2]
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
