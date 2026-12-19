"""OSI-104 near-real-time ASCAT ocean winds and circulation analysis."""
import base64
from datetime import timedelta
from http.client import HTTPException
import gzip
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import tempfile
import time
from urllib.parse import quote, urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import numpy as np

from circulation_center import solve_center
from dvorak_rules import instant
from hsd_inputs import local_xy, xy_to_latlon

BASE = Path(__file__).resolve().parent
CACHE = BASE / "缓存/ascat"
API = "https://api.eumetsat.int"
PRODUCT = "EO:EUM:DAT:METOP:OSI-104"
_TOKEN_CACHE = {}
_QUERY_CACHE = {}


def credentials():
    names = ("EUMETSAT_KEY", "EUMETSAT_SECRET")
    values = {k: os.getenv(k, "").strip() for k in names}
    env = BASE.parent / ".env"
    if not all(values.values()) and env.is_file():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            k, _, v = line.strip().removeprefix("export ").partition("=")
            k = k.strip()
            if k in values and not values[k]:
                try:
                    values[k] = " ".join(shlex.split(v, comments=True))
                except ValueError:
                    continue
    return tuple(values.values())


def request(req, timeout=30):
    for attempt in range(2):
        try:
            with urlopen(req, timeout=timeout) as response:
                return response.read()
        except HTTPError as exc:
            if attempt or exc.code < 500:
                raise
        except (OSError, HTTPException):
            if attempt:
                raise


def authorize(pair):
    now = time.monotonic()
    cached = _TOKEN_CACHE.get(pair)
    if cached and now < cached[1]:
        return cached[0]
    basic = base64.b64encode(":".join(pair).encode()).decode()
    req = Request(API+"/token", b"grant_type=client_credentials")
    req.add_unredirected_header("Authorization", "Basic "+basic)
    payload = json.loads(request(req))
    token = payload["access_token"]
    ttl = max(0., float(payload["expires_in"]) - 60) if "expires_in" in payload else 600
    _TOKEN_CACHE[pair] = token, now + ttl
    return token


def boxes(center):
    lat, lon = center
    half = min(180., 1.4/max(.001, math.cos(math.radians(lat))))
    west, east = lon-half, lon+half
    south, north = max(-90., lat-1.4), min(90., lat+1.4)
    if west < -180:
        return [(west+360, south, 180, north), (-180, south, east, north)]
    if east > 180:
        return [(west, south, 180, north), (-180, south, east-360, north)]
    return [(west, south, east, north)]


def query(now, hours, bbox):
    # Cover the next ten-minute scan and small center shifts. retrieve() still
    # checks the actual swath and observation time against the original window.
    west, south, east, north = bbox
    clock = time.monotonic()
    for key, (expires, features) in list(_QUERY_CACHE.items()):
        if clock >= expires:
            del _QUERY_CACHE[key]
            continue
        start, span, (w, s, e, n) = key
        if (span == hours and start <= now <= start + timedelta(seconds=900)
                and w <= west and s <= south and e >= east and n >= north):
            return features.copy()
    area = (max(-180, west-.25), max(-90, south-.25), min(180, east+.25), min(90, north+.25))
    window = timedelta(hours=hours)
    params = dict(format="json", pi=PRODUCT, dtstart=(now-window).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  dtend=(now+window+timedelta(seconds=900)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  bbox=",".join(map(str, area)), c=100)
    features = json.loads(request(API+"/data/search-products/2.0.0/os?"+urlencode(params)))["features"]
    _QUERY_CACHE[now, hours, area] = time.monotonic()+900, features
    return features.copy()


def unpack(data):
    if data.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            data = z.read(next(n for n in z.namelist() if n.lower().endswith((".nc", ".gz"))))
    return gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data


def download(identifier, token):
    if not re.fullmatch(r"[\w.-]+", identifier):
        raise ValueError
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (identifier+".zip")
    if path.exists():
        return unpack(path.read_bytes())
    url = API+"/data/download/1.0.0/collections/"+quote(PRODUCT, safe="")+"/products/"+identifier
    req = Request(url)
    req.add_unredirected_header("Authorization", "Bearer "+token)
    data = request(req, 90)
    raw = unpack(data)
    if not raw.startswith((b"CDF", b"\x89HDF")):
        raise ValueError
    with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".part", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return raw


FIELDS = {"lat", "lon", "wind_speed", "wind_dir", "wvc_quality_flag", "time"}


def classic(data, fields=FIELDS, global_attrs=None, *, stream=None):
    """CDF-1/2 header and interleaved records. Keep packed numeric views."""
    if stream is None:
        stream = io.BytesIO(data)
    else:
        stream.seek(0)
    magic = stream.read(4)
    if magic not in (b"CDF\x01", b"CDF\x02"):
        raise ValueError
    types = {1: "i1", 2: "S1", 3: ">i2", 4: ">i4", 5: ">f4", 6: ">f8"}

    def uint(fmt=">I"):
        return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))[0]

    def entries(tag):
        kind, count = uint(), uint()
        if (kind, count) != (0, 0) and kind != tag:
            raise ValueError
        return range(count)

    def packed(size):
        offset = stream.tell()
        stream.seek((size+3)//4*4, 1)
        return memoryview(data)[offset:offset+size]

    def name():
        return bytes(packed(uint())).decode()

    def attributes():
        attrs = {}
        for _ in entries(12):
            key, kind, count = name(), uint(), uint()
            dtype = np.dtype(types[kind])
            block = packed(count*dtype.itemsize)
            attrs[key] = (bytes(block).rstrip(b"\0").decode(errors="replace") if kind == 2
                          else np.frombuffer(block, dtype, count))
        return attrs

    records = uint()
    dims = []
    for _ in entries(10):
        name()
        dims.append(uint())
    metadata = attributes()
    if global_attrs is not None:
        global_attrs.update(metadata)
    variables = {}
    strides = []
    for _ in entries(11):
        key = name()
        shape = tuple(dims[uint()] for _ in range(uint()))
        attrs, dtype, size = attributes(), np.dtype(types[uint()]), uint()
        begin = uint(">Q" if magic[-1] == 2 else ">I")
        record = bool(shape and shape[0] == 0)
        if record:
            strides.append(size)
            shape = (records, *shape[1:])
        if fields is None or key in fields:
            variables[key] = shape, attrs, dtype, begin, record
    for key, (shape, attrs, dtype, begin, record) in variables.items():
        if record and not records:
            arr = np.empty(shape, dtype)
        elif record and len(strides) > 1:
            inner = tuple(dtype.itemsize*math.prod(shape[i+1:]) for i in range(1, len(shape)))
            arr = np.ndarray(shape, dtype, data, begin, (sum(strides), *inner))
        else:
            arr = np.frombuffer(data, dtype, math.prod(shape), begin).reshape(shape)
        yield key, arr, attrs


def read_nc(data):
    data = unpack(data)
    if data.startswith(b"\x89HDF\r\n\x1a\n"):
        import h5py
        with h5py.File(io.BytesIO(data), "r") as h:
            fields = [(k, h[k][...], dict(h[k].attrs)) for k in FIELDS if k in h]
    else:
        fields = classic(data)
    result = {}
    for key, raw, attrs in fields:
        if key == "wvc_quality_flag":
            result[key] = raw, attrs
            continue
        arr = raw.astype(float)
        for field in ("_FillValue", "missing_value"):
            if field in attrs:
                arr[np.isin(raw, attrs[field])] = np.nan
        result[key] = arr*attrs.get("scale_factor", 1.)+attrs.get("add_offset", 0.), attrs
    return result


def wind_components(speed, direction, attrs):
    convention = " ".join(str(attrs.get(k, "")) for k in ("standard_name", "long_name"))
    signed = -speed if "from" in convention.lower() else speed
    angle = np.deg2rad(direction)
    return signed*np.sin(angle), signed*np.cos(angle)


def cf_text(value):
    value = np.asarray(value).item()
    return (value.decode() if isinstance(value, bytes) else str(value)).strip()


def quality(flags, attrs, speed, *, include_surface=False):
    masks = np.asarray(attrs.get("flag_masks", [])).ravel().astype(np.int64).tolist()
    meanings = cf_text(attrs.get("flag_meanings", ""))
    surface = 16384+32768
    # OSI-104 defaults for legacy files without CF flag descriptions.
    bad, wet = 1024+8192+16384+32768+65536+131072+4194304, 512
    if masks and len(masks) == len(meanings.split()):
        bad = wet = surface = 0
        for mask, label in zip(masks, meanings.lower().split()):
            if "land" in label or "ice" in label:
                surface |= mask
            if re.search("land|ice|knmi|variational|var_qc|not_usable|not_successful|not_enough|heavy_rain", label):
                bad |= mask
            elif "rain" in label:
                wet |= mask
    bits = flags.astype(np.int64)
    rain = (bits & wet) != 0
    reject = ((bits & bad) != 0) | (rain & (speed >= 20))
    for name in ("_FillValue", "missing_value"):
        if name in attrs:
            reject |= np.isin(flags, attrs[name])
    result = reject, rain, dict(flag_masks=masks, flag_meanings=meanings)
    return (*result, (bits & surface) != 0) if include_surface else result


def observed_time(fields, core, fallback):
    if "time" not in fields:
        return fallback
    values, meta = fields["time"]
    units = cf_text(meta.get("units", "")).removesuffix(" UTC")
    unit, _, epoch = units.partition(" since ")
    if values.ndim == 1 and core.ndim == 2 and len(values) == len(core):
        values = values[:, None]
    times = np.broadcast_to(values, core.shape)[core]
    times = times[np.isfinite(times)]
    if not len(times) or not epoch:
        return fallback
    seconds = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400}[unit]
    return instant(epoch)+timedelta(seconds=float(np.median(times))*seconds)


def analyze(fields, center, search_km, fallback):
    lat, lon, speed, direction = (fields[k][0] for k in ("lat", "lon", "wind_speed", "wind_dir"))
    x, y = local_xy(lat, lon, *center)
    radius = np.hypot(x, y)
    reject, rain, qc, surface = quality(*fields["wvc_quality_flag"], speed, include_surface=True)
    reject |= ~(np.isfinite(speed) & (speed > 0) & (direction >= 0) & (direction <= 360))
    core = (radius <= 140) & ~reject
    if core.sum() < 16:
        return None
    when = observed_time(fields, core, fallback)
    near = radius <= max(320, search_km+200)
    u, v = wind_components(speed[near], direction[near], fields["wind_dir"][1])
    weights = np.where(reject[near], 0., np.where(rain[near], .3, 1.))
    fit = solve_center(x[near], y[near], u, v, weights, lat=center[0], search_km=search_km)
    inner = (np.hypot(x-fit.center[0], y-fit.center[1]) <= 60) & ~surface
    # Missing retrievals count against coverage, but cannot dilute the
    # high-wind fraction among the speeds actually measured.
    measured = inner & np.isfinite(speed)
    strong = (inner.sum() >= 8 and measured.any() and (speed[measured] > 28).mean() >= .3
              and (reject[inner] | rain[inner]).mean() >= .25)
    target = list(map(float, xy_to_latlon(*fit.center, *center)))
    summary = dict(overpass_utc=when.isoformat().replace("+00:00", "Z"), raw_center=target,
                   confidence=fit.confidence, score=fit.score, n_vectors=fit.n_vectors,
                   quadrants=fit.quadrants, max_wind_kt=float(speed[core].max()*3600/1852))
    return dict(summary=summary, origin=center, when=when, strong=bool(strong), qc=qc, fit=fit,
                core_count=int(core.sum()), vectors=(x[near], y[near], u, v, weights, lat[near]))


def candidates(now, center, hours):
    found = {}
    window = timedelta(hours=hours)
    for bbox in boxes(center):
        for feature in query(now, hours, bbox):
            dates = feature["properties"]["date"].split("/")
            start, end = instant(dates[0]), instant(dates[-1])
            if start > now+window or end < now-window:
                continue
            found[feature["id"]] = (start+(end-start)/2, start, end)
    return sorted(found.items(), key=lambda pair: abs(pair[1][0]-now))


def retrieve(now, center, hours=5., search_km=75., guard=True, *, center_at=None):
    """Keep remote exceptions, response bodies and request details private."""
    best = None
    failed = False
    try:
        pair = credentials()
        if not all(pair):
            return None, "missing_credentials"
        token = authorize(pair)
        for identifier, (mid, start, end) in candidates(now, center, hours):
            # A whole orbit spans ~102 minutes. Compare actual core times.
            if best and max(start-now, now-end) > abs(best["when"]-now):
                continue
            try:
                for attempt in range(2):
                    try:
                        data = download(identifier, token)
                        break
                    except HTTPError as exc:
                        if exc.code != 401:
                            raise
                        _TOKEN_CACHE.pop(pair, None)
                        if attempt:
                            raise
                        token = authorize(pair)
                fields = read_nc(data)
                scene = analyze(fields, center, search_km, mid)
                if scene and center_at is not None:
                    offset = (scene["when"]-now)/timedelta(hours=1)
                    if 0 < abs(offset) <= hours:
                        target = center_at(offset)
                        scene = analyze(fields, target, search_km, mid)
            except Exception:
                failed = True
                continue
            if scene is None or abs(scene["when"]-now) > timedelta(hours=hours):
                continue
            match = re.search(r"metop([abc])", identifier, re.I)
            scene["summary"]["platform"] = "Metop-"+match[1].upper() if match else "Metop"
            if not best or abs(scene["when"]-now) < abs(best["when"]-now):
                best = scene
    except Exception:
        return None, "network_or_data_error"
    if not best:
        return None, "network_or_data_error" if failed else "insufficient_coverage"
    if guard and best["strong"]:
        return best, "storm_too_strong"
    return best, "low_confidence" if best["summary"]["confidence"] == "low" else None
