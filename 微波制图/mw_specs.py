"""Band and width syntax shared by the interactive launcher and batch CLI."""
from dataclasses import dataclass
import math
import re


def parse_band(raw):
    width = None
    # Keep 89 / 91 and separated polarization names together before splitting off a width.
    raw = re.sub(r"\s*/\s*", "/", raw)
    parts = raw.rsplit(maxsplit=1)
    if len(parts) == 2 and parts[1].upper() not in ("H", "V", "PCT", "COLOR", "C", "RGB"):
        raw, width = parts
    choice = "".join(raw.split()).upper()
    if choice in ("", "89", "91", "89/91"):
        return 89, None, width
    high = re.fullmatch(r"(?:89|91|89/91)?(H|V|PCT)", choice)
    if high:
        return 89, high[1], width
    low = re.fullmatch(r"(\d+(?:\.\d+)?)(H|V|PCT|COLOR|C|RGB)?", choice)
    if low:
        freq, pol = low.groups()
        if freq in ("36", "36.5", "36.64", "36.75", "37", "37.0"):
            band = 37
        elif freq in ("10", "10.65", "10.7", "10.85"):
            band = 10
        else:
            band = None
        if band is not None:
            color = band == 37 and pol in ("COLOR", "C", "RGB")
            if pol not in (None, "H") and not color:
                raise ValueError("10 GHz 仅支持 H 极化，37 GHz 仅支持 H 极化或 37COLOR。")
            return band, "COLOR" if color else "H", width
    raise ValueError("请选择 89/91（可选 H / V / PCT）、37、37color 或 10 GHz。")


def parse_width(raw, default_width, allow_smooth):
    value = "".join(raw.split()).lower() or str(default_width)
    if value in ("w", "wide", "全景"):
        value = "1000s"
    style = ""
    if value.endswith(("s", "p")):
        if not allow_smooth:
            raise ValueError("w / 全景及 s、p 后缀仅支持 89/91 GHz 单幅图和 37COLOR，10H、37H 或四联请填数字宽度。")
        style = value[-1]
        value = value[:-1]
    try:
        width = float(value)
    except ValueError:
        raise ValueError("画面宽度须为正数，单位 km。") from None
    if not math.isfinite(width) or width <= 0:
        raise ValueError("画面宽度须为正数，单位 km。")
    return value, style


@dataclass(frozen=True)
class Spec:
    band: int
    channel: str
    width: str
    style: str = ""

    def __str__(self):
        return f"{self.band}{self.channel}:{self.width}{self.style}"


def is_preset(raw):
    return re.match(r"^(?:all|套图)(?:\s|:|$)", raw.strip(), re.I) is not None


def parse_specs(items, *, online):
    """Keep explicit 10H distinct from the optional low-frequency preset member."""
    defaults = {89: 120 if online else 100, 37: 500, 10: 600}
    specs = []
    explicit_ten = False
    for item in items:
        raw = item.strip()
        if not raw or raw.count(":") > 1 or raw.endswith(":") or raw.startswith(":"):
            raise ValueError(f"波段规格无效：{item!r}")
        raw = raw.replace(":", " ")
        if is_preset(raw):
            parts = raw.split()
            if len(parts) > 2:
                raise ValueError("套图只能指定一个眼墙画幅。")
            width, _ = parse_width(parts[1] if len(parts) == 2 else "", defaults[89], False)
            specs.extend([Spec(89, "PCT", width), Spec(89, "H", width),
                          Spec(89, "PCT", "1000", "s"), Spec(89, "H", "1000", "s"),
                          Spec(37, "COLOR", "500"), Spec(10, "H", "600")])
        else:
            band, channel, token = parse_band(raw)
            width, style = parse_width(token or "", defaults[band], band == 89 or channel == "COLOR")
            specs.append(Spec(band, channel or "PCT", width, style))
            explicit_ten |= band == 10
        if not 20 <= float(width) <= 1400:
            raise ValueError("画面宽度须在 20–1400 km 范围内。")
    anchor = 10 if explicit_ten else 89 if any(s.band == 89 for s in specs) else specs[0].band
    return specs, anchor
