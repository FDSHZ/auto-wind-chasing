"""Himawari FLDK infrared HSD segments. Public pixel coordinates are one-based."""
import bz2
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from pathlib import Path
import struct
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

UTC = timezone.utc
SWITCH = datetime(2022, 12, 13, 5, tzinfo=UTC)
NOMINAL = dict(sub_lon=140.7, CFAC=20466275, LFAC=20466275,
               COFF=2750.5, LOFF=2750.5, rs=42164., req=6378.137, rpol=6356.7523)


def segment_url(time, band, seg):
    if not 7 <= band <= 16 or not 1 <= seg <= 10:
        raise ValueError("需要 B07–16 和分段 1–10")
    time = time.astimezone(UTC)
    sat = 9 if time >= SWITCH else 8
    return (f"https://noaa-himawari{sat}.s3.amazonaws.com/AHI-L1b-FLDK/"
            f"{time:%Y/%m/%d/%H%M}/HS_H0{sat}_{time:%Y%m%d_%H%M}_"
            f"B{band:02d}_FLDK_R20_S{seg:02d}10.DAT.bz2")


def fetch(url, cache, refresh=False):
    dest = Path(cache) / url.rsplit("/", 1)[1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not refresh and dest.is_file() and dest.stat().st_size:
        return dest
    part = dest.with_name(dest.name + ".part")
    with urlopen(Request(url, method="HEAD"), timeout=25) as response:
        size = int(response.headers.get("Content-Length", 0))
    if size <= 0:
        raise OSError("缺少有效 Content-Length")
    start = part.stat().st_size if part.exists() and not refresh else 0
    if start > size:
        start = 0
    for attempt in range(5):  # Initial GET plus at most four retries.
        if start == size:
            break
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            response = urlopen(Request(url, headers=headers), timeout=60)
        except HTTPError as exc:
            if 400 <= exc.code < 500 or attempt == 4:
                raise
            continue
        except (OSError, IncompleteRead):
            if attempt == 4:
                raise
            continue
        with response:
            if response.status == 200:
                start = 0
            elif (response.status != 206 or response.headers.get("Content-Range")
                  != f"bytes {start}-{size-1}/{size}"):
                raise OSError("无效 Content-Range")
            if int(response.headers.get("Content-Length", 0)) != size - start:
                raise OSError("响应长度与分段不符")
            with part.open("ab" if start else "wb") as stream:
                while True:
                    try:
                        chunk = response.read(262144)
                    except IncompleteRead as exc:
                        stream.write(exc.partial)
                        break
                    except OSError:
                        if attempt == 4:
                            raise
                        break
                    if not chunk:
                        break
                    stream.write(chunk)
        start = part.stat().st_size
        if start > size:
            raise OSError("分段超过预期长度")
    if part.stat().st_size != size:
        raise OSError(f"分段下载未完成，可重试续传 {part}")
    part.replace(dest)
    return dest


def download(utc, band, segments, cache="缓存"):
    latest = utc == "latest"
    if latest:
        now = datetime.now(UTC)
        time = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0)
    else:
        time = datetime.fromisoformat(utc.replace("Z", "+00:00"))
        time = time.astimezone(UTC) if time.tzinfo else time.replace(tzinfo=UTC)
        if time.minute % 10 or time.second or time.microsecond:
            raise ValueError("UTC 须为整十分钟")
    for _ in range(36):
        try:
            return time, [fetch(segment_url(time, band, s), cache) for s in segments]
        except HTTPError as exc:
            if not latest or exc.code not in (403, 404):
                raise
            time -= timedelta(minutes=10)
    raise FileNotFoundError("最近六小时无可用完整帧")


def parse_hsd(data):
    blocks = {}
    pos = 0
    for number in range(1, 12):
        fmt = "<BI" if number == 10 else "<BH"
        ident, length = struct.unpack_from(fmt, data, pos)
        if ident != number or length < struct.calcsize(fmt) or pos + length > len(data):
            raise ValueError(f"HSD 块 {number} 无效")
        blocks[number] = memoryview(data)[pos:pos+length]
        pos += length
    meta = {}

    def read(block, offset, fmt, names):
        meta.update(zip(names.split(), struct.unpack_from("<" + fmt, blocks[block], offset),
                        strict=True))

    read(2, 3, "3H", "bits columns lines")
    read(3, 3, "dIIff3d", "sub_lon CFAC LFAC COFF LOFF rs req rpol")
    read(5, 3, "HdHHH5d", "band_num central_wavelength valid_bits count_error "
         "count_outside gain constant c0 c1 c2")
    read(5, 83, "3d", "c h k")
    read(7, 3, "BBH", "total_segments segment_num first_line")
    if meta["bits"] != 16 or not 7 <= meta["band_num"] <= 16:
        raise ValueError("仅支持 16 bit HSD 红外通道")
    shape = meta["lines"], meta["columns"]
    counts = np.frombuffer(data, "<u2", offset=pos).reshape(shape)
    return meta, counts


def read_hsd(path):
    data = Path(path).read_bytes()
    return parse_hsd(bz2.decompress(data) if data.startswith(b"BZh") else data)


def calibrate(counts, m):
    radiance = (counts.astype(float) * m["gain"] + m["constant"]) * 1e6
    ok = ((counts < 65534) & (counts != m["count_error"])
          & (counts != m["count_outside"]) & (radiance > 0))
    wave = m["central_wavelength"] * 1e-6
    c, h, k = m["c"], m["h"], m["k"]
    eff = h*c / (k*wave*np.log1p(2*h*c*c / (wave**5 * np.where(ok, radiance, np.nan))))
    return m["c0"] + eff*(m["c1"] + eff*m["c2"]) - 273.15


def project(lat, lon, m=NOMINAL):
    phi, delta = np.radians(lat), np.radians(lon - m["sub_lon"])
    q = (m["rpol"] / m["req"])**2
    n = m["req"] / np.sqrt(np.cos(phi)**2 + q*np.sin(phi)**2)
    x = n*np.cos(phi)*np.cos(delta)
    y = n*np.cos(phi)*np.sin(delta)
    z = q*n*np.sin(phi)
    visible = x*(m["rs"]-x) >= y*y + z*z/q
    scan = np.degrees(np.arctan2(y, m["rs"]-x))
    tilt = np.degrees(np.arctan2(-z, np.hypot(m["rs"]-x, y)))
    line = m["LOFF"] + tilt*m["LFAC"]/65536
    col = m["COFF"] + scan*m["CFAC"]/65536
    return np.where(visible, line, np.nan), np.where(visible, col, np.nan)


def required_segments(lat, lon):
    line, _ = project(lat, lon)
    if not np.isfinite(line).any():
        raise ValueError("窗口在可视圆盘外")
    lo, hi = np.floor([np.nanmin(line)+0.5, np.nanmax(line)+0.5]).astype(int)
    segments = list(range(max(1, (lo-1)//550+1), min(10, (hi-1)//550+1)+1))
    if not 1 <= len(segments) <= 2:
        raise ValueError("请缩小窗口至一至两个分段")
    return segments


def sample(frames, lat, lon):
    out = np.full(np.broadcast(lat, lon).shape, np.nan)
    for m, counts in frames:
        line, col = project(lat, lon, m)
        row = np.floor(np.nan_to_num(line)+0.5).astype(int) - m["first_line"]
        ix = np.floor(np.nan_to_num(col)+0.5).astype(int) - 1
        valid = (row >= 0) & (row < m["lines"]) & (ix >= 0) & (ix < m["columns"])
        out[valid] = calibrate(counts[row[valid], ix[valid]], m)
    return out
