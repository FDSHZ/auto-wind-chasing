"""Himawari FLDK HSD segments. Public pixel coordinates are one-based."""
import bz2
import gzip
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from io import BytesIO
import zipfile
import json
import os
import re
from xml.etree import ElementTree
from datetime import datetime, timedelta, timezone
from http.client import HTTPException, IncompleteRead
from pathlib import Path
import struct
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

import grid_ir

UTC = timezone.utc
HSD_START = datetime(2015, 7, 7, tzinfo=UTC)
SEGMENT_START = datetime(2019, 12, 9, 18, 10, tzinfo=UTC)
GRID_START = datetime(1980, 1, 1, tzinfo=UTC)
SWITCH = datetime(2022, 12, 13, 5, tzinfo=UTC)
NOMINAL = dict(sub_lon=140.7, CFAC=20466275, LFAC=20466275,
               COFF=2750.5, LOFF=2750.5, rs=42164., req=6378.137, rpol=6356.7523)
EARTH_KM = 6371.0088
NMI_KM = 1.852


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


def grid(center, radius, step):
    axis = np.arange(-round(radius/step), round(radius/step)+1)*step*NMI_KM
    return xy_to_latlon(axis[None, :], -axis[:, None], *center)


def segment_url(time, band, seg=None):
    if not 1 <= band <= 16 or (seg is not None and not 1 <= seg <= 10):
        raise ValueError("需要 B01–16 和分段 1–10")
    resolution = "05" if band == 3 else "10" if band <= 4 else "20"
    time = time.astimezone(UTC)
    sat = 9 if time >= SWITCH else 8
    suffix = "S0101" if seg is None else f"S{seg:02d}10"
    return (f"https://noaa-himawari{sat}.s3.amazonaws.com/AHI-L1b-FLDK/"
            f"{time:%Y/%m/%d/%H%M}/HS_H0{sat}_{time:%Y%m%d_%H%M}_"
            f"B{band:02d}_FLDK_R{resolution}_{suffix}.DAT.bz2")


def _is_cached(cache, url):
    path = Path(cache) / url.rsplit("/", 1)[-1]
    return path.is_file() and path.stat().st_size > 0


def band_urls(time, band, segments, cache=None):
    time = time.astimezone(UTC) if time.tzinfo else time.replace(tzinfo=UTC)
    full_url = segment_url(time, band, None)
    if cache and _is_cached(cache, full_url):
        return [full_url]
    seg_urls = [segment_url(time, band, s) for s in segments]
    if time < SEGMENT_START:
        if cache and seg_urls and all(_is_cached(cache, u) for u in seg_urls):
            return seg_urls
        return [full_url]
    return seg_urls


def _content_length(response):
    size = int(response.headers.get("Content-Length", 0))
    if size <= 0:
        raise OSError("缺少有效 Content-Length")
    return size


def fetch(url, cache, refresh=False):
    dest = Path(cache) / url.rsplit("/", 1)[-1]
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
    start = part.stat().st_size if not refresh and part.exists() else 0
    size = None
    if start:
        with urlopen(Request(url, method="HEAD"), timeout=25) as response:
            size = _content_length(response)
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
                length = _content_length(response)
                if start and length != size:
                    raise OSError("响应长度与分段不符")
                start = 0
                size = length
            elif (not start or response.status != 206 or response.headers.get("Content-Range")
                  != f"bytes {start}-{size-1}/{size}"):
                raise OSError("无效 Content-Range")
            elif int(response.headers.get("Content-Length", 0)) != size - start:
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


def fetch_many(urls, cache, max_workers=4, refresh=False):
    """Download compressed segments only. Preserve input order and duplicates."""
    urls = list(urls)
    paths = {}
    pending = []
    for url in dict.fromkeys(urls):
        path = Path(cache) / url.rsplit("/", 1)[-1]
        if not refresh and path.is_file() and path.stat().st_size:
            paths[url] = path
        else:
            pending.append(url)

    def get(url):
        return fetch(url, cache, refresh=True) if refresh else fetch(url, cache)

    if len(pending) <= 1:
        for url in pending:
            paths[url] = get(url)
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
            jobs = {pool.submit(get, url): url for url in pending}
            try:
                for job in as_completed(jobs):
                    paths[jobs[job]] = job.result()
            finally:
                for job in jobs:
                    job.cancel()
    return [paths[url] for url in urls]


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
        urls = band_urls(time, band, segments, cache)
        try:
            return time, fetch_many(urls, cache)
        except HTTPError as exc:
            if not latest and SEGMENT_START <= time < SWITCH and exc.code in (403, 404):
                full_url = segment_url(time, band, None)
                if urls != [full_url]:
                    return time, fetch_many([full_url], cache)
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
RAMMB = "https://rammb-data.cira.colostate.edu/tc_realtime/"
NHC = "https://ftp.nhc.noaa.gov/atcf/"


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

    issued = re.search(r"\bAB(?:PW|IO)\d{2}\s+\w+\s+(\d{6})", body)
    if not issued:
        issued = re.search(r"\b(\d{6})Z", body)
    if issued:
        dt = warning_time(issued[1], now)
        blocks = re.split(r"\(INVEST\s+(9\d[WPSABEC])\)", body)
        for number, paragraph in zip(blocks[1::2], blocks[2::2]):
            paragraph = re.split(r"\(\d+\)\s+|//", paragraph)[0]
            current = re.search(r"(?:NOW (?:LOCATED )?|HAS PERSISTED |IS LOCATED )NEAR\s+" +
                                position, paragraph)
            if current:
                yield fix(number, "INVEST", dt, *current.groups())


def recent_decks(index, basins, now):
    # Apache directory listings may be formatted as <pre> or as a table.
    plain = re.sub(r"<[^>]+>", " ", index).replace("&nbsp;", " ")
    pattern = (r"\b(b([a-z]{2})((?:[0-4]|9)\d)(\d{4})\.dat)\s+"
               r"(\d{4}-\d\d-\d\d|\d\d-[a-z]{3}-\d{4})\s+(\d\d:\d\d)")
    for filename, basin, number, season, day, hour in re.findall(pattern, plain, re.I):
        if basin.lower() not in basins or abs(int(season)-now.year) > 1:
            continue
        fmt = "%Y-%m-%d" if day[4] == "-" else "%d-%b-%Y"
        try:
            modified = datetime.strptime(day+" "+hour, fmt+" %H:%M").replace(tzinfo=UTC)
        except ValueError:
            continue
        if -timedelta(hours=6) <= now-modified <= timedelta(days=2):
            yield filename, basin.upper(), number


def active_deck(body, basin, number, now, numbered_positions):
    rows = []
    for line in body.splitlines():
        parts = [s.strip().upper() for s in line.split(",")]
        if len(parts) < 11 or parts[4] != "BEST":
            continue
        if parts[:2] != [basin, number]:
            # Some retired invest files also contain the renumbered storm.
            return None
        rows.append(line)
    if not rows:
        return None
    deck = parse_bdeck("\n".join(rows), "B")
    point = deck["points"][-1]
    dt = datetime.fromisoformat(point["utc"].replace("Z", "+00:00"))
    invest = number.startswith("9")
    if not -timedelta(hours=3) <= now-dt <= timedelta(hours=18 if invest else 24):
        return None
    name = deck["storm"].partition("-")[2]
    status = point["status"]
    if invest and (name or status not in ("", "DB", "LO", "WV", "IN", "XX")):
        return None
    if not invest and status in ("EX", "ET", "LO", "WV", "DS", "MD"):
        return None
    if not invest:
        # A newly numbered deck may carry over the disturbance's exact fixes
        # even while the original DB file is still listed and recently updated.
        numbered_positions.update((basin.lower(), p["utc"][:16]+"Z", round(p["lat"], 1), round(p["lon"], 1))
                                  for p in deck["points"])
    lon = point["lon"]
    if basin == "SH":
        suffix = "S" if 0 <= lon < 135 else "P"
    elif basin == "IO":
        suffix = "A" if lon < 77 else "B"
    else:
        suffix = SUFFIX[basin]
    return number+suffix, "INVEST" if invest else name.upper(), dt, [point["lat"], lon]


def rammb_ids(body):
    pattern = r"storm\.asp\?storm_identifier=([a-z]{2})((?:[0-4]|9)\d)(\d{4})"
    seen = {}
    for basin, number, year in re.findall(pattern, body, re.I):
        b = basin.lower()
        seen.setdefault(b + number + year, (b, number, year))
    return sorted(seen.values())


def active_rammb(body, basin, number, year, now, numbered_positions):
    storm_id = f"{basin}{number}{year}"
    track = parse_rammb(body, "B", storm_id)
    point = track["points"][-1]
    dt = datetime.fromisoformat(point["utc"].replace("Z", "+00:00"))
    invest = number.startswith("9")
    if not -timedelta(hours=3) <= now-dt <= timedelta(hours=18 if invest else 24):
        return None
    name = track["storm"].partition("-")[2]
    if invest and name:
        return None
    if not invest:
        numbered_positions.update(
            (basin.lower(), p["utc"][:16]+"Z", round(p["lat"], 1), round(p["lon"], 1))
            for p in track["points"])
    lon = point["lon"]
    if basin == "SH":
        suffix = "S" if 0 <= lon < 135 else "P"
    elif basin == "IO":
        suffix = "A" if lon < 77 else "B"
    else:
        suffix = SUFFIX[basin]
    return number+suffix, "INVEST" if invest else name.upper(), dt, [point["lat"], lon]


def active_number(source, number, dt):
    parsed = normalize_storm_number(number, source=source, year=dt.year)
    if parsed and parsed.basin == "sh" and dt.month >= 7 and len(str(number)) == 3:
        parsed = normalize_storm_number(number, source=source, year=dt.year+1)
    return parsed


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
        utc = dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")
        parsed = active_number(source, number, dt)
        key = source, parsed[:3] if parsed else number
        if key not in fixes or fixes[key]["utc"] < utc:
            fixes[key] = dict(source=source, id=number, name=name, utc=utc, center=[lat, lon])
            if parsed and parsed.basin == "sh" and parsed.year != utc[:4]:
                fixes[key]["season"] = parsed.year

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
    for product in products + ["abpwweb.txt", "abioweb.txt"]:
        try:
            body = read(JTWC_BASE + "products/" + product)
            for item in jtwc_fixes(body, now):
                add("JTWC", *item)
        except errors:
            failures.append("JTWC " + product)
    def drop_renumbered(source, numbered_positions):
        for key, fix in list(fixes.items()):
            agency, identity = key
            if agency == source and isinstance(identity, tuple) and identity[1].startswith("9"):
                coord = (identity[2], fix["utc"], round(fix["center"][0], 1), round(fix["center"][1], 1))
                if coord in numbered_positions:
                    del fixes[key]

    jtwc_numbered = set()
    try:
        for basin, number, year in rammb_ids(read(RAMMB + "index.asp")):
            if basin not in {"wp", "sh", "io"}:
                continue
            storm_id = f"{basin}{number}{year}"
            try:
                body = read(f"{RAMMB}storm.asp?storm_identifier={storm_id}")
                item = active_rammb(body, basin.upper(), number, year, now, jtwc_numbered)
                if item:
                    add("JTWC", *item)
            except errors:
                failures.append(storm_id)
    except errors:
        failures.append("CIRA RAMMB")
    drop_renumbered("JTWC", jtwc_numbered)

    nhc_numbered = set()
    try:
        for filename, basin, number in recent_decks(read(NHC+"btk/"), {"al", "ep", "cp"}, now):
            try:
                item = active_deck(read(NHC+"btk/"+filename), basin, number, now, nhc_numbered)
                if item:
                    add("NHC", *item)
            except errors:
                failures.append(filename)
    except errors:
        failures.append("NHC ATCF")
    drop_renumbered("NHC", nhc_numbered)
    if disk_only:
        fixes = {k: v for k, v in fixes.items() if on_disk(*v["center"])}
    status = f"葵花可视范围内 {len(fixes)} 个初猜" if fixes else "暂未获取可视范围内的活跃系统"
    if not disk_only:
        status = f"全球共 {len(fixes)} 条活跃系统定位" if fixes else "暂未获取全球活跃系统"
    if failures:
        status += "，以下来源未能读取，请稍后重试：" + "、".join(failures)
    return dict(status=status, storms=list(fixes.values()))


def on_disk(lat, lon):
    return bool(np.isfinite(project(lat, lon)[0]))


def uses_hsd(time, lat, lon):
    return time >= HSD_START and on_disk(lat, lon)


def grid_path(target, center, cache):
    """Match a local IR scene before fetching a three-hourly GridSat scan."""
    tolerance = timedelta(minutes=90)
    invalid = (OSError, ValueError, EOFError, KeyError, IndexError, OverflowError, struct.error,
               zipfile.BadZipFile, HTTPException)
    matches = []
    for path in Path(cache).glob("*"):
        if not grid_ir.is_grid(path) or not path.is_file():
            continue
        is_gridsat = path.name.startswith("GRIDSAT-B1.")
        global_gridsat = is_gridsat and path.suffix.lower() == ".nc"
        stamp = grid_ir.timestamp(path.name) if is_gridsat else None
        if is_gridsat and stamp and abs(stamp-target) > tolerance:
            continue
        try:
            with grid_ir.open_grid(path, target) as scene:
                if scene.time is None or abs(scene.time-target) > tolerance:
                    continue
                if not (global_gridsat and stamp is not None):
                    if not np.isfinite(scene.sample(*grid(center, 60, 2))).any():
                        continue
                matches.append((abs(scene.time-target), global_gridsat, path))
        except invalid:
            continue
    if matches:
        return min(matches)[2]
    slot = target + tolerance
    slot = slot.replace(hour=slot.hour//3*3, minute=0, second=0, microsecond=0)
    name = f"{slot:%Y}/GRIDSAT-B1.{slot:%Y.%m.%d.%H}.v02r01.nc"
    path = Path(cache)/Path(name).name
    errors = []
    for base in ("https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/data/",
                 "https://www.ncei.noaa.gov/data/geostationary-ir-channel-brightness-temperature-gridsat-b1/access/"):
        try:
            downloaded = fetch(base+name, cache, refresh=True) if path.exists() else fetch(base+name, cache)
            # Some mirrors serve an HTML error page with HTTP 200.
            with grid_ir.open_grid(downloaded, target) as scene:
                if scene.time is None or abs(scene.time-target) > tolerance:
                    raise ValueError("GridSat-B1 时间不匹配")
            return downloaded
        except invalid as exc:
            errors.append(str(exc))
    raise OSError("GridSat-B1 下载失败 " + " / ".join(errors))


def nearby_times(utc):
    slot = (utc + timedelta(minutes=5)).replace(second=0, microsecond=0)
    slot = slot.replace(minute=slot.minute // 10 * 10)
    for offset in (0, -10, 10, -20, 20):
        yield slot + timedelta(minutes=offset)


def storm_name(raw):
    name = raw.strip().upper()
    if name in {"INVEST", "NONAME", "UNNAMED", "UNKNOWN", "NAME", "NONE"}:
        return ""
    return name.title() if re.fullmatch(r"[A-Z]+(?:-[A-Z]+)*", name) else ""


def track_point(time, lat, lon, wind=None, status="", storm_class=None):
    if not -90 <= lat <= 90 or not -180 <= lon <= 360:
        raise ValueError("路径经纬度越界")
    if wind is not None and not 0 <= wind < float("inf"):
        raise ValueError("路径风速无效")
    time = time.astimezone(UTC) if time.tzinfo else time.replace(tzinfo=UTC)
    return dict(utc=time.isoformat().replace("+00:00", "Z"), lat=lat,
                lon=lon if lon <= 180 else lon-360, wind_kt=wind,
                status=status, storm_class=storm_class)


def make_track(source, code, name, points):
    unique = {p["utc"]: p for p in points}
    if not unique:
        raise ValueError("未解析到有效路径")
    return dict(source=source, storm=code + ("-" + name if name else ""),
                points=sorted(unique.values(), key=lambda p: datetime.fromisoformat(p["utc"].replace("Z", "+00:00"))))


def parse_bdeck(body, code=None):
    points, name = {}, ""
    identity = None
    for line in body.splitlines():
        fields = [s.strip().upper() for s in line.split(",")]
        if len(fields) < 11 or not re.fullmatch(r"\d{10}", fields[2]):
            continue
        if identity is None:
            identity = fields[:2]
        elif fields[:2] != identity:
            raise ValueError("请提供单个风暴的 b-deck")
        if len(fields) > 27:
            name = storm_name(fields[27]) or name
        if fields[2] in points:
            continue
        lat, lon = fields[6:8]
        if not re.fullmatch(r"\d+[NS]", lat) or not re.fullmatch(r"\d+[EW]", lon):
            continue
        time = datetime.strptime(fields[2], "%Y%m%d%H")
        points[fields[2]] = track_point(
            time, int(lat[:-1]) / (10 if lat[-1] == "N" else -10),
            int(lon[:-1]) / (10 if lon[-1] == "E" else -10),
            int(fields[8]) if fields[8].isdigit() else None, fields[10])
    if not code and points:
        code = min(points)[:4] + identity[1] + identity[0]
    return make_track("jtwc", code, name, points.values())


class TrackTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.heading = []
        self.in_heading = False
        self.row = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag in ("title", "h1", "h2"):
            self.in_heading = True
        elif tag == "tr":
            self.row = []
        elif tag in ("th", "td"):
            self.cell = []

    def handle_data(self, data):
        if self.in_heading:
            self.heading.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("title", "h1", "h2"):
            self.in_heading = False
        elif tag in ("th", "td") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)


def table_number(row, index):
    if index is None or index >= len(row):
        return None
    cell = row[index]
    value = re.search(r"-?\d+(?:\.\d+)?", cell)
    if not value:
        return None
    return float(value[0]) * (-1 if cell.endswith(("S", "W")) else 1)


RAMMB_LABELS = {"TROPICAL", "SUBTROPICAL", "EXTRATROPICAL", "POST-TROPICAL",
                "CYCLONE", "DEPRESSION", "STORM", "TYPHOON", "HURRICANE",
                "DISTURBANCE", "REMNANTS", "LOW", "SYSTEM"}


def rammb_name(title, storm_id):
    match = re.search(rf"\b{re.escape(storm_id)}\s*-\s*(.+)", title, re.I)
    if not match:
        return ""
    cleaned = re.sub(r"\([^)]*\)", " ", match[1])
    cleaned = re.split(r"\s+-\s+", cleaned)[0]
    tokens = cleaned.split()
    if not tokens:
        return ""
    last = tokens[-1].upper()
    if last in RAMMB_LABELS or re.fullmatch(r"\d{2}[A-Z]{1,2}", last):
        return ""
    return storm_name(last)


def parse_rammb(body, code=None, storm_id=None):
    marker = re.search(r"track\s+history", body, re.I)
    if not marker:
        raise ValueError("RAMMB 页面缺少 Track History")
    table_match = re.search(r"<table\b[^>]*>.*?</table>", body[marker.end():], re.I | re.S)
    if not table_match:
        raise ValueError("RAMMB 页面缺少 Track History 表格")
    name = ""
    if storm_id:
        for tag in re.finditer(r"<(?:title|h2)\b[^>]*>.*?</(?:title|h2)>", body[:marker.start()], re.I | re.S):
            heading = TrackTable()
            heading.feed(tag[0])
            name = rammb_name(" ".join(heading.heading), storm_id)
            if name:
                break
    table = TrackTable()
    table.feed(table_match[0])
    invest = bool(storm_id and re.match(r"^[a-z]{2}9\d\d{4}$", storm_id, re.I))
    points, columns = [], {}
    for row in table.rows:
        headers = [c.lower() for c in row]
        if any("synoptic" in c or c == "time" for c in headers) and any(c.startswith("lat") for c in headers):
            columns = {}
            for i, cell in enumerate(headers):
                if "synoptic" in cell or cell == "time":
                    columns.setdefault("time", i)
                elif cell.startswith("lat"):
                    columns.setdefault("lat", i)
                elif cell.startswith("lon"):
                    columns.setdefault("lon", i)
                elif "intensity" in cell or "wind" in cell:
                    columns.setdefault("wind", i)
            continue
        if len(row) < 4:
            continue
        t_idx = columns.get("time", 0)
        lat_idx = columns.get("lat", 1)
        lon_idx = columns.get("lon", 2)
        wind_idx = columns.get("wind", 3)
        if max(t_idx, lat_idx, lon_idx) >= len(row):
            continue
        match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})[T\s]+(\d{2}:\d{2})(?::\d{2})?Z?", row[t_idx].strip())
        if not match:
            continue
        lat = table_number(row, lat_idx)
        lon = table_number(row, lon_idx)
        if lat is None or lon is None:
            continue
        wind_raw = table_number(row, wind_idx)
        wind = int(round(wind_raw)) if wind_raw is not None and wind_raw >= 0 else None
        if invest or wind is None or wind < 25:
            status = "DB"
        elif wind < 34:
            status = "TD"
        elif wind < 64:
            status = "TS"
        else:
            status = "TY"
        when = datetime.strptime(f"{match[1]} {match[2]}", "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        points.append(track_point(when, lat, lon, wind, status))
    return make_track("jtwc", code or (storm_id.upper() if storm_id else "RAMMB"), name, points)


def parse_digital_typhoon(body, code):
    table = TrackTable()
    table.feed(body)
    title = " ".join(table.heading)
    match = re.search(r"(?:\d{4,6}\s*[(（]|Typhoon\s+Name\s*[:：])\s*([A-Za-z-]+)", title, re.I)
    name = storm_name(match[1]) if match else ""
    points, columns = [], {}
    for row in table.rows:
        headers = [c.lower() for c in row]
        if any(c.startswith("lat") for c in headers):
            columns = {}
            for i, cell in enumerate(headers):
                for key in ("lat", "lon", "class", "wind"):
                    if key in cell and "radius" not in cell:
                        columns.setdefault(key, i)
            continue
        if len(row) >= 2 and headers[0] in ("name", "typhoon name"):
            name = name or storm_name(row[1])
        date = re.match(r"(\d{4})[-/.\s]+(\d{1,2})[-/.\s]+(\d{1,2})[T\s]+(\d{1,2})(?::?(\d\d))?",
                        " ".join(row))
        if not date:
            continue
        # A date header may span separate year, month, day and hour cells.
        first = next(i for i in range(1, len(row)+1) if len(" ".join(row[:i])) >= date.end())
        if columns:
            offset = max(0, first - columns["lat"])
            indices = {key: i+offset for key, i in columns.items()}
        else:
            indices = {"lat": first, "lon": first+1, "wind": first+3, "class": first+4}
        lat = table_number(row, indices["lat"])
        lon = table_number(row, indices.get("lon"))
        if lat is None or lon is None:
            continue
        time = datetime(*map(int, date.groups("0")))
        grade = table_number(row, indices.get("class"))
        points.append(track_point(time, lat, lon, table_number(row, indices.get("wind")),
                                  storm_class=int(grade) if grade is not None else None))
    return make_track("jma", code, name, points)


def parse_bst(body, code):
    points, name = [], ""
    for line in body.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "66666":
            if points:
                raise ValueError("请提供单个风暴的 JMA bst")
            code = fields[1]
            name = next((storm_name(s) for s in fields[2:] if storm_name(s)), "")
        elif len(fields) >= 6 and re.fullmatch(r"\d{8}", fields[0]):
            time = datetime.strptime(fields[0], "%y%m%d%H")
            wind = int(fields[6]) if len(fields) > 6 and re.fullmatch(r"\d{1,3}", fields[6]) else None
            points.append(track_point(time, int(fields[3])/10, int(fields[4])/10,
                                      wind, storm_class=int(fields[2])))
    return make_track("jma", code, name, points)


def local_track(path):
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip() and not line.lstrip().startswith(("#", "//"))]
    code = re.sub(r"[^\w.-]", "_", path.stem).lstrip(".") or "track"
    body = "\n".join(lines)
    if re.search(r"^[A-Za-z]{2}\s*,\s*\d+\s*,\s*\d{10}", body, re.M):
        return parse_bdeck(body, code)
    if re.search(r"^(?:66666\s|\d{8}\s+002\s)", body, re.M):
        return parse_bst(body, code)
    points = []
    for line in lines:
        if not line[0].isdigit():
            continue
        fields = re.split(r"[,\s]+", line)
        if len(fields) > 1 and ":" in fields[1]:
            fields[:2] = ["T".join(fields[:2])]
        if len(fields) < 3:
            raise ValueError(f"路径缺少时间或经纬度 {line}")
        time = datetime.fromisoformat(fields[0].replace("Z", "+00:00"))
        wind = float(fields[3]) if len(fields) > 3 and fields[3] else None
        points.append(track_point(time, float(fields[1]), float(fields[2]), wind))
    return make_track("local", code, "", points)


BASINS = {"W": "wp", "S": "sh", "P": "sh", "A": "io", "B": "io", "C": "cp", "E": "ep", "L": "al"}
SUFFIX = {"WP": "W", "SH": "SH", "IO": "IO", "CP": "C", "EP": "E", "AL": "L"}


class StormNumber(NamedTuple):
    year: str
    number: str
    basin: str
    code: str

    @property
    def aliases(self):
        if not self.basin:
            return {self.code}
        prefix = self.year + self.number
        basin = self.basin.upper()
        return {basin + self.number + self.year, prefix + basin,
                *(prefix + r for r, b in BASINS.items() if b == self.basin)}


def normalize_storm_number(value, *, source=None, year=None):
    """Parse an online track ID or an active feed number with its observation year."""
    token = str(value).upper()
    source = source.upper() if source else None
    year = str(year or datetime.now(UTC).year)
    if source not in ("JTWC", "NHC"):
        digits = token.removeprefix("T")
        if source == "JMA" and re.fullmatch(r"\d{1,2}", digits):
            digits = year + digits.zfill(2)
        if re.fullmatch(r"\d{4}|\d{6}", digits):
            full = "20" + digits if len(digits) == 4 else digits
            return StormNumber(full[:4], full[4:], "", full[-4:])
        if source == "JMA":
            return None

    prefix = re.fullmatch(r"(WP|SH|IO|CP|EP|AL)(\d{2})(\d{4}|\d{2})?", token)
    if prefix:
        region, number, season = prefix.groups()
        if source is None and len(season or "") != 4:
            return None
    else:
        suffix = re.fullmatch(r"(\d{4}|\d{2})?(\d{2})([WSPABCEL]|WP|SH|IO|CP|EP|AL)", token)
        if not suffix:
            return None
        season, number, region = suffix.groups()
    season = season or year
    if len(season) == 2:
        season = "20" + season
    basin = BASINS.get(region, region.lower())
    # Active SH advisories use S, while b-deck replay keeps the SH basin code.
    ending = SUFFIX.get(region, region)
    if source == "JTWC" and not prefix:
        ending = region
    elif source == "JTWC" and region == "SH":
        ending = "S"
    return StormNumber(season, number, basin, season + number + ending)


def jtwc_track(year, number, basin, code):
    filename = f"b{basin}{number}{year}.dat"
    storm_id = f"{basin}{number}{year}"
    rammb_url = f"{RAMMB}storm.asp?storm_identifier={storm_id}"
    urls = [f"https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/{year}/{filename}",
            rammb_url,
            f"{JTWC_BASE}products/best-tracks/{year}/{year}s-b{basin}/b{basin}{year}.zip"]
    if basin in ("al", "ep", "cp"):
        nhc = [NHC+"btk/"+filename, urls[0], f"{NHC}archive/{year}/{filename}.gz",
               f"{NHC}archive/{year}/{filename}"]
        urls = nhc if basin == "al" else nhc + urls[1:]
    errors = []
    for url in urls:
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read()
            if url == rammb_url:
                return parse_rammb(data.decode("utf-8-sig"), code, storm_id)
            if url.endswith(".zip"):
                with zipfile.ZipFile(BytesIO(data)) as archive:
                    member = next((s for s in archive.namelist()
                                   if Path(s).name.lower() == filename), None)
                    if not member:
                        raise ValueError(f"归档缺少 {filename}")
                    data = archive.read(member)
            if data.startswith(b"\x1f\x8b"):
                data = gzip.decompress(data)
            result = parse_bdeck(data.decode("utf-8-sig"), code)
            if url.startswith(NHC):
                result["source"] = "nhc"
            return result
        except (OSError, HTTPException, ValueError, EOFError, zipfile.BadZipFile) as exc:
            errors.append(f"{url} {exc}")
    raise ValueError("ATCF 路径读取失败 " + " / ".join(errors))


def online_track(storm):
    if not storm.basin:
        full = storm.year + storm.number
        url = f"https://agora.ex.nii.ac.jp/digital-typhoon/summary/wnp/l/{full}.html.en"
        return parse_digital_typhoon(read_feed(url), storm.code)
    return jtwc_track(storm.year, storm.number, storm.basin, storm.code)


def replay_track(value):
    path = Path(value).expanduser()
    if path.is_file():
        return local_track(path)
    storm = normalize_storm_number(value)
    if storm is None:
        raise ValueError("请输入 JMA、JTWC、NHC 编号或已有路径文件")
    return online_track(storm)
