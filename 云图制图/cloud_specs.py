"""云图规格与 UTC 序列。解析套图时可以先保留占位，等实际扫描时刻确定后展开。"""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from fractions import Fraction
import re


BANDS = {
    "BD": (13,), "OTT": (13,), "VIS": (3,), "EVIS": (3,),
    "PVIS": (7, 13, 15), "PVISB": (7, 13, 15), "AWV": (8, 9, 10),
}
DEFAULT_WIDTH = dict(BD=800, OTT=800, VIS=500, EVIS=500, PVIS=800, PVISB=800, AWV=1600)


@dataclass(frozen=True)
class Spec:
    kind: str
    width_km: int

    @property
    def bands(self):
        return BANDS[self.kind]


@dataclass(frozen=True)
class Preset:
    width_km: int | None = None


def parse_width(text):
    value = str(text).strip().lower()
    if value in ("w", "wide", "全景"):
        return 1800
    if value == "e":
        return 300
    if re.fullmatch(r"\d{3,4}", value) and 100 <= int(value) <= 2400:
        return int(value)
    raise ValueError(f"画幅 {text!r} 无效，请输入 100–2400 公里、e 或 w（全景）")


def expand_presets(specs, solar_zenith_deg):
    result = []
    for item in specs:
        if isinstance(item, Preset):
            daylight = ("VIS", "EVIS") if solar_zenith_deg <= 85 else ("PVIS",)
            for kind in ("BD", "OTT", *daylight, "AWV"):
                width = None if kind == "AWV" else item.width_km
                result.append(Spec(kind, width or DEFAULT_WIDTH[kind]))
        else:
            result.append(item)
    return list(dict.fromkeys(result))


def parse_specs(text, solar_zenith_deg=None):
    if not isinstance(text, str):
        text = ",".join(text)
    result = []
    for part in re.split("[,，]", text):
        match = re.fullmatch(r"([^\s:]+)(?:(?:\s*:\s*|\s+)([^\s:]+))?", part.strip())
        if not match:
            raise ValueError(f"云图规格无效：{part}")
        kind = match[1].upper()
        width = parse_width(match[2]) if match[2] else None
        if kind in ("ALL", "套图"):
            result.append(Preset(width))
        elif kind in BANDS:
            result.append(Spec(kind, width or DEFAULT_WIDTH[kind]))
        else:
            raise ValueError(f"未知云图种类：{kind}")
    return result if solar_zenith_deg is None else expand_presets(result, solar_zenith_deg)


def skip_reason(kind, solar_zenith_deg):
    kind = kind.upper()
    z = solar_zenith_deg
    if kind in ("VIS", "EVIS") and z > 85:
        return f"夜间太阳天顶角 {z:.1f}° > 85°，跳过可见光 {kind}"
    if kind in ("PVIS", "PVISB") and z < 80:
        return f"白天太阳天顶角 {z:.1f}° < 80°（B07 受太阳反射污染），跳过伪可见光 {kind}"
    return None


def parse_utc(value):
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(value.strip().upper())
        except ValueError as exc:
            raise ValueError(f"UTC 时间无效：{value}") from exc
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def expand_times(text, now=None):
    """latest 返回当前 2.5 分钟槽上界，在线调用方从这里回溯可用扫描。"""
    text = text.strip()
    if text.lower() == "latest":
        now = parse_utc(now or datetime.now(UTC))
        return [now.replace(minute=0, second=0, microsecond=0) + timedelta(
            seconds=(now.minute * 60 + now.second) // 150 * 150)]
    limits = re.split(r"~|\.\.", text)
    if len(limits) == 1 and "@" not in text:
        return [parse_utc(text)]
    if len(limits) != 2:
        raise ValueError("时间区间格式应为 起~止@步长")
    end, _, step = limits[1].partition("@")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([mh])", step.strip().lower())
    if not match:
        raise ValueError("请指定时间步长，例如 @2.5m、@10m 或 @1h")
    seconds = Fraction(match[1]) * (60 if match[2] == "m" else 3600)
    if seconds <= 0 or seconds % 150:
        raise ValueError("步长必须为 2.5 分钟的正整数倍")
    start = parse_utc(limits[0])
    end = end.strip()
    if re.fullmatch(r"\d{2}:\d{2}(?::\d{2})?[Zz]?", end):
        end = f"{start.date()}T{end}"
    stop = parse_utc(end)
    if start > stop:
        raise ValueError("起始时间不能晚于结束时间")
    if seconds > (stop-start).total_seconds():
        return [start]
    delta = timedelta(seconds=int(seconds))
    return [start + i * delta for i in range((stop - start) // delta + 1)]
