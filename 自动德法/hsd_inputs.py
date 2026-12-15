"""Himawari FLDK HSD segments. Public pixel coordinates are one-based."""
import bz2
import json
import os
import re
from xml.etree import ElementTree
from datetime import datetime, timedelta, timezone
from http.client import HTTPException, IncompleteRead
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
    if not 1 <= band <= 16 or not 1 <= seg <= 10:
        raise ValueError("需要 B01–16 和分段 1–10")
    resolution = "05" if band == 3 else "10" if band <= 4 else "20"
    time = time.astimezone(UTC)
    sat = 9 if time >= SWITCH else 8
    return (f"https://noaa-himawari{sat}.s3.amazonaws.com/AHI-L1b-FLDK/"
            f"{time:%Y/%m/%d/%H%M}/HS_H0{sat}_{time:%Y%m%d_%H%M}_"
            f"B{band:02d}_FLDK_R{resolution}_S{seg:02d}10.DAT.bz2")


def fetch(url, cache, refresh=False):
    dest = Path(cache) / url.rsplit("/", 1)[1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not refresh and dest.is_file() and dest.stat().st_size:
        return dest
    part = dest.with_name(f"{dest.name}.part.{os.getpid()}")
    if not refresh and not part.exists():
        # Atomically claim a resumable segment from the old naming scheme.
        try:
            dest.with_name(dest.name + ".part").rename(part)
        except FileNotFoundError:
            pass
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
    os.replace(part, dest)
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
    read(5, 3, "HdHHH2d", "band_num central_wavelength valid_bits count_error "
         "count_outside gain constant")
    if meta["band_num"] <= 6:
        read(5, 35, "d", "albedo_coeff")
    else:
        read(5, 35, "3d", "c0 c1 c2")
        read(5, 83, "3d", "c h k")
    read(7, 3, "BBH", "total_segments segment_num first_line")
    if meta["bits"] != 16 or not 1 <= meta["band_num"] <= 16:
        raise ValueError("仅支持 16 bit HSD B01–16")
    shape = meta["lines"], meta["columns"]
    counts = np.frombuffer(data, "<u2", offset=pos).reshape(shape)
    return meta, counts


def read_hsd(path):
    data = Path(path).read_bytes()
    return parse_hsd(bz2.decompress(data) if data.startswith(b"BZh") else data)


def calibrate(counts, m):
    radiance = counts.astype(float) * m["gain"] + m["constant"]
    ok = ((counts < 65534) & (counts != m["count_error"])
          & (counts != m["count_outside"]))
    if m["band_num"] <= 6:
        return np.where(ok & (radiance >= 0), radiance*m["albedo_coeff"], np.nan)
    radiance *= 1e6
    ok &= radiance > 0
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


JMA_BASE = "https://www.jma.go.jp/bosai/typhoon/data/"
JTWC_BASE = "https://www.metoc.navy.mil/jtwc/"


def read_feed(url):
    with urlopen(url, timeout=10) as response:
        return response.read().decode("utf-8-sig")


def jma_fix(target, forecast, specs):
    rows = forecast if isinstance(forecast, list) else [forecast]
    obs = next((r for r in rows if r.get("part") in ("a", "analysis")), rows[0])
    if isinstance(specs, list):
        specs = specs[0] if specs else {}
    fields = {**target, **specs, **obs}
    number = (fields.get("typhoonNumber") or fields.get("number")
              or target.get("tcCode") or target["tropicalCyclone"])
    name = fields.get("name") or fields.get("nameEn") or fields.get("typhoonName") or ""
    dt = datetime.fromisoformat(obs.get("time") or obs["validTime"])
    return str(number), name, dt.replace(tzinfo=dt.tzinfo or UTC), obs["center"]


def warning_time(code, now):
    # WMO warning times omit month and year.
    dates = [now + timedelta(days=i) for i in range(-16, 17)]
    day = min((d for d in dates if d.day == int(code[:2])), key=lambda d: abs(d-now))
    return day.replace(hour=int(code[2:4]), minute=int(code[4:]), second=0, microsecond=0)


def jtwc_fixes(body, now):
    body = " ".join(body.upper().split())
    storm = r"\b((?:WP|SH|IO|EP|CP)\d{2}(?:\d{2,4})?|\d{2}[WPSABEC])\s*\(([^)]+)\)"
    position = r"(\d+(?:\.\d+)?)\s*([NS])\s+(\d+(?:\.\d+)?)\s*([EW])"

    def fix(number, name, dt, lat, ns, lon, ew):
        return number, name, dt, (float(lat)*(-1 if ns == "S" else 1),
                                  float(lon)*(-1 if ew == "W" else 1))

    ident = re.search(storm, body)
    loc = re.search(r"WARNING POSITION:\s*(\d{6})Z\s*-*\s*NEAR\s+" + position, body)
    if ident and loc:
        yield fix(*ident.groups(), warning_time(loc[1], now), *loc.groups()[1:])
    advisory = (r"AT (\d{2}[A-Z]{3}\d{2,4} \d{4})Z, [^,.]{1,60}?" + storm
                + r" WAS LOCATED NEAR " + position)
    for found in re.finditer(advisory, body):
        fmt = "%d%b%y %H%M" if len(found[1]) == 12 else "%d%b%Y %H%M"
        dt = datetime.strptime(found[1], fmt).replace(tzinfo=UTC)
        yield fix(found[2], found[3], dt, *found.groups()[3:])


def active_storms(read=read_feed, now=None, *, disk_only=True):
    now = now or datetime.now(UTC)
    fixes = {}
    failures = []
    errors = (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError,
              AttributeError, ElementTree.ParseError, OverflowError)

    def add(source, number, name, dt, center):
        lat, lon = map(float, center)
        if not (-90 <= lat <= 90 and -180 <= lon <= 360):
            return
        if lon > 180:
            lon -= 360
        if disk_only and not np.isfinite(project(lat, lon)).all():
            return
        utc = dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")
        key = source, number
        if key not in fixes or fixes[key]["utc"] < utc:
            fixes[key] = dict(source=source, id=number, name=name, utc=utc, center=[lat, lon])

    try:
        targets = json.loads(read(JMA_BASE + "targetTc.json"))
        for target in targets:
            try:
                if target.get("category") == "LOW":
                    continue
                code = target.get("tcCode") or target["tropicalCyclone"]
                if not re.fullmatch(r"[\w-]+", str(code)):
                    continue
                base = f"{JMA_BASE}{code}/"
                forecast = json.loads(read(base + "forecast.json"))
                try:
                    specs = json.loads(read(base + "specifications.json"))
                except errors:
                    failures.append("JMA 名称")
                    specs = {}
                add("JMA", *jma_fix(target, forecast, specs))
            except errors:
                failures.append("JMA 实况")
    except errors:
        failures.append("JMA")

    products = []
    try:
        rss = ElementTree.fromstring(read(JTWC_BASE + "rss/jtwc.rss"))
        links = " ".join(rss.itertext())
        products = sorted(set(re.findall(r"\b(?:wp|sh|io|ep|cp)\d{4,6}web\.txt", links.lower())))
    except errors:
        failures.append("JTWC RSS")
    for product in products + ["abpwweb.txt"]:
        try:
            body = read(JTWC_BASE + "products/" + product)
            for item in jtwc_fixes(body, now):
                add("JTWC", *item)
        except errors:
            failures.append("JTWC " + product)
    status = f"葵花可视范围内 {len(fixes)} 个初猜" if fixes else "暂未获取可视范围内的活跃系统"
    if not disk_only:
        status = f"全球共 {len(fixes)} 条活跃系统定位" if fixes else "暂未获取全球活跃系统"
    if failures:
        status += "，以下来源未能读取，请稍后重试：" + "、".join(failures)
    return dict(status=status, storms=list(fixes.values()))
