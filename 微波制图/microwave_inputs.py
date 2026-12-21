"""Read geolocated horizontal and vertical brightness temperatures by instrument."""

import gzip
import re
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import copyfileobj
from struct import unpack_from

import h5py
import numpy as np


@dataclass(frozen=True)
class Instrument:
    key: str
    title: str
    frequency: float
    footprint: tuple[float, float] | None  # High-band nominal axes in km.
    sample_gap: float

    def band(self, channel):
        if channel == "COLOR":
            return "37COLOR"
        if 10 <= self.frequency <= 11:
            return f"{self.frequency:g}{channel}"
        if 36 <= self.frequency <= 37.5:
            return f"37{channel}"
        return f"{int(self.frequency)}{channel}"


INSTRUMENTS = {
    "amsr2": Instrument("amsr2", "AMSR2", 89.0, (3.0, 5.0), 7.5),
    "amsr3": Instrument("amsr3", "AMSR3", 89.0, (3.0, 5.0), 7.5),
    "gmi": Instrument("gmi", "GPM GMI", 89.0, (4.6, 7.7), 10.0),
    "ssmis": Instrument("ssmis", "SSMIS", 91.665, (13.1, 14.4), 20.0),
    "mwi": Instrument("mwi", "WSF-M1 MWI", 89.0, (10.0, 15.0), 10.0),
}
for platform in ("f16", "f17", "f18"):
    INSTRUMENTS[platform] = replace(INSTRUMENTS["ssmis"], key=platform,
                                    title=f"SSMIS {platform.upper()}")


@dataclass
class Scene:
    horns: dict
    center: tuple[float, float] | None
    instrument: Instrument
    product: str
    time_utc: str | None = None
    low_horns: dict | None = None


def as_text(value):
    if value is None or np.size(value) != 1:
        return ""
    value = np.asarray(value).item()
    return value.decode("utf-8", errors="replace").strip() if isinstance(value, bytes) else str(value).strip()


def sensor_key(value):
    key = re.sub(r"[^a-z0-9]", "", as_text(value).lower())
    match = re.fullmatch(r"(?:ssmis)?(?:dmsp)?f(1[678])(?:ssmis)?", key)
    if not match:
        match = re.fullmatch(r"dmsp(1[678])", key)
    if match:
        return f"f{match[1]}"
    return {
        "asmr2": "amsr2", "asmr3": "amsr3", "gpmgmi": "gmi",
        "wsfm": "mwi", "wsfm1": "mwi", "wsfm1mwi": "mwi", "wsfmmwi": "mwi",
    }.get(key, key)


def metadata_sensor(instrument, platform=""):
    key = sensor_key(instrument)
    satellite = sensor_key(platform)
    if key == "ssmis" and satellite in ("f16", "f17", "f18"):
        return satellite
    return key if key in INSTRUMENTS else None


LOW_BANDS = {10: (10.5, 11.0), 37: (36.0, 37.5)}
SSMIS_KEYS = ("ssmis", "f16", "f17", "f18")
NO_SSMIS_10 = "SSMIS 无 10 GHz 通道，请改选 37 或 91 GHz"


def matches_frequency(freq, band):
    if band in LOW_BANDS:
        lower, upper = LOW_BANDS[band]
        return lower <= freq <= upper
    return abs(freq - band) < 0.75


def instrument_for(detected, requested, time_utc=None, *, band=89):
    if band == 10 and (detected in SSMIS_KEYS or requested in SSMIS_KEYS):
        raise ValueError(NO_SSMIS_10)
    if requested != "auto" and detected and detected != requested:
        pair = {requested, detected}
        if "ssmis" in pair and pair <= {"ssmis", "f16", "f17", "f18"}:
            requested = detected if requested == "ssmis" else requested
        else:
            raise ValueError(f"文件识别为 {INSTRUMENTS[detected].title}，手选的是 {INSTRUMENTS[requested].title}。请核对仪器。")
    key = detected if requested == "auto" else requested
    if key is None:
        raise ValueError("无法识别仪器。若文件内已有原始亮温和定位数组，请试着手选仪器。")
    instrument = INSTRUMENTS[key]
    if band in LOW_BANDS:
        if key == "mwi":
            freq = 10.85 if band == 10 else 36.75
        elif band == 10:
            freq = 10.65
        else:
            freq = 37.0 if key in SSMIS_KEYS else 36.64 if key == "gmi" else 36.5
        return replace(instrument, frequency=freq, footprint=None, sample_gap=30.0)
    if key == "gmi" and time_utc and time_utc[:10] < "2023-11-08":
        instrument = replace(instrument, footprint=(4.4, 7.2))
    return instrument


def metadata_center(metadata):
    for key in ("chart_center_latlon", "storm_center_from_archive"):
        if key not in metadata:
            continue
        try:
            lat, lon = np.asarray(metadata[key], dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        if -90 <= lat <= 90 and -180 <= lon <= 360:
            return float(lat), float(lon - 360 if lon > 180 else lon)
    return None


def needed_channels(channel):
    return ("V", "H") if channel in ("PCT", "COLOR") else (channel,)


def cleaned_tb(values):
    return np.where((values >= 10) & (values <= 500), values, np.nan)


def read_npz_scene(path, channel, requested, band=89):
    horns = {}
    channels = needed_channels(channel)
    with np.load(path, allow_pickle=False) as data:
        center = metadata_center(data)
        time_utc = as_text(data.get("overpass_utc")) or None
        tag = as_text(data.get("sensor")) or as_text(data.get("instrument_name"))
        detected = metadata_sensor(tag, data.get("platform_name"))
        if tag and detected is None:
            raise ValueError(f"NPZ 标明的仪器暂不支持：{tag}")
        instrument = instrument_for(detected or ("amsr2" if requested == "auto" else None),
                                    requested, time_utc, band=band)
        if band in LOW_BANDS and "frequency_ghz" in data:
            freq = float(as_text(data["frequency_ghz"]))
            if not matches_frequency(freq, band):
                raise ValueError(f"NPZ 的 {freq:g} GHz 与所选波段不符。")
            instrument = replace(instrument, frequency=freq)
        for horn in ("A", "B"):
            if f"lat_{horn}" not in data:
                continue
            missing = [f"{key}_{horn}" for key in ("lon", *channels) if f"{key}_{horn}" not in data]
            if missing:
                raise ValueError(f"NPZ 缺少 {instrument.band(channel)} 所需数组：{'、'.join(missing)}。")
            fields = {key: data[f"{key}_{horn}"] for key in ("lat", "lon", *channels)}
            for key in channels:
                fields[key] = cleaned_tb(fields[key])
            if f"valid_{horn}" in data:
                fields["valid"] = data[f"valid_{horn}"].astype(bool)
            horns[horn] = fields
    if not horns:
        raise ValueError("NPZ 需包含 lat_A、lon_A 和所需的 H_A / V_A，或对应的 B 数组。")
    return Scene(horns, center, instrument, "NPZ", time_utc)


def hdf_array(dataset, selection=Ellipsis, fallback_scale=1.0):
    values = np.asarray(dataset[selection], dtype=float)
    for attr in ("_FillValue", "missing_value"):
        for sentinel in np.asarray(dataset.attrs.get(attr, [])).ravel():
            values[values == sentinel] = np.nan
    scale = as_text(dataset.attrs.get("scale_factor", dataset.attrs.get("SCALE FACTOR")))
    offset = as_text(dataset.attrs.get("add_offset"))
    return values * (float(scale) if scale else fallback_scale) + (float(offset) if offset else 0)


def fields_at(group, lat_name, lon_name):
    return {"lat": hdf_array(group[lat_name]), "lon": hdf_array(group[lon_name])}


def amsr2_low_position(attrs, horn, shape, band=37):
    # JAXA L1B §4.1 (57): rotate the odd 89A ray in the local scan frame.
    if not horn or len(shape) != 2 or horn["lat"].shape != (shape[0], 2*shape[1]):
        return None
    coefficients = []
    prefix = "10G-" if band == 10 else "36G-"
    for key in ("CoRegistrationParameterA1", "CoRegistrationParameterA2"):
        match = re.search(prefix + r"([-+]?\d+(?:\.\d+)?)", as_text(attrs.get(key)))
        if not match:
            return None
        coefficients.append(float(match[1]))
    valid = (abs(horn["lat"]) <= 90) & (horn["lon"] >= -180) & (horn["lon"] <= 360)
    lat = np.radians(np.where(valid, horn["lat"], np.nan))
    lon = np.radians(horn["lon"])
    rays = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)
    ex, next_ray = rays[..., ::2, :], rays[..., 1::2, :]
    normal = np.cross(ex, next_ray)
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    theta = np.arctan2(length, (ex*next_ray).sum(-1, keepdims=True))
    ez = normal / np.maximum(length, 1e-15)
    a, b = (c*theta for c in coefficients)
    point = np.cos(b)*(np.cos(a)*ex + np.sin(a)*np.cross(ez, ex)) + np.sin(b)*ez
    x, y, z = np.moveaxis(point, -1, 0)
    return dict(lat=np.degrees(np.arctan2(z, np.hypot(x, y))), lon=np.degrees(np.arctan2(y, x)))


def jaxa_tb(tb):
    scale = .01 if tb.dtype.kind in "iu" else 1.
    return cleaned_tb(hdf_array(tb, fallback_scale=scale))


def amsr2_low(file, datasets, horns, band=37, channel="PCT", freq="36.5"):
    names = {pol: f"Brightness Temperature ({freq}GHz,{pol})" for pol in needed_channels(channel)}
    if not all(k in datasets for k in names.values()):
        return None

    def scan(array):
        return array if channel in ("H", "COLOR") and array.ndim == 2 else array.squeeze()

    fields = {pol: scan(jaxa_tb(file[datasets[name]])) for pol, name in names.items()}
    shape = next(iter(fields.values())).shape
    for suffix in (freq, freq.split(".")[0], freq+"GHz"):
        keys = [f"{axis} of Observation Point for {suffix}" for axis in ("Latitude", "Longitude")]
        if all(k in datasets for k in keys):
            fields.update({k: scan(hdf_array(file[datasets[name]]))
                           for k, name in zip(("lat", "lon"), keys)})
            break
    else:
        if channel in ("H", "COLOR"):
            keys = ("Latitude of Observation Point for 89A", "Longitude of Observation Point for 89A")
            if not all(k in datasets for k in keys):
                return None
            horns = {"A": {k: scan(hdf_array(file[datasets[name]]))
                           for k, name in zip(("lat", "lon"), keys)}}
        position = amsr2_low_position(file.attrs, horns.get("A"), shape, band)
        if position is None:
            return None
        fields.update(position)
    if "Pixel Data Quality 6 to 36" in datasets:
        quality = scan(file[datasets["Pixel Data Quality 6 to 36"]][...])
        if quality.shape == shape:
            fields["valid"] = quality == 0
    return {"": fields} if all(a.shape == shape for a in fields.values()) else None


def read_jaxa(file, datasets, channel, instrument, band=89):
    time_keys = ("ObservationStartDateTime", "time_coverage_start", "ApproximateSceneTimeUTC")
    times = (as_text(file.attrs.get(key)) for key in time_keys)
    time_utc = next((time for time in times if time), None)
    if band in LOW_BANDS:
        for freq in (("10.7", "10.65") if band == 10 else ("36.5",)):
            horns = amsr2_low(file, datasets, {}, band, channel, freq)
            if horns:
                return Scene(horns, metadata_center(file.attrs), replace(instrument, frequency=float(freq)),
                             "JAXA AMSR2 L1B", time_utc)
        raise ValueError(f"AMSR2 缺少 {instrument.band(channel)} 亮温、定位或配准系数。")
    horns = {}
    quality_key = datasets.get("Pixel Data Quality 89")
    quality = file[quality_key][...].squeeze() if quality_key else None
    for horn in ("A", "B"):
        lat_key = f"Latitude of Observation Point for 89{horn}"
        lon_key = f"Longitude of Observation Point for 89{horn}"
        if lat_key not in datasets:
            continue
        fields = {name: hdf_array(file[datasets[key]]).squeeze()
                  for name, key in (("lat", lat_key), ("lon", lon_key))}
        for pol in needed_channels(channel):
            tb = file[datasets[f"Brightness Temperature (89.0GHz-{horn},{pol})"]]
            fields[pol] = jaxa_tb(tb).squeeze()
        if quality is not None and quality.shape == fields["lat"].shape:
            fields["valid"] = quality == 0
        horns[horn] = fields
    low = amsr2_low(file, datasets, horns) if channel == "PCT" else None
    return Scene(horns, metadata_center(file.attrs), instrument, "JAXA AMSR2 L1B", time_utc, low)


def amsr3_fields(file, band, channel):
    fields = fields_at(file, f"Latitude_P{band}", f"Longitude_P{band}")
    for pol in needed_channels(channel):
        name = f"Tb_Ch{band}{pol}"
        fields[pol] = jaxa_tb(file[name])
        if f"{name}_Quality" in file:
            good = file[f"{name}_Quality"][...] == 0
            fields["valid"] = fields.get("valid", True) & good
    return fields


def read_amsr3_l1b(file, channel, instrument, band=89):
    time_utc = as_text(file.attrs.get("time_coverage_start")) or None
    if band in LOW_BANDS:
        fields = amsr3_fields(file, "10" if band == 10 else "36", channel)
        return Scene({"": fields}, metadata_center(file.attrs), instrument, "JAXA AMSR3 L1B", time_utc)
    horns = {}
    for horn in ("A", "B"):
        lat_name = f"Latitude_P89{horn}"
        if lat_name not in file:
            continue
        horns[horn] = amsr3_fields(file, f"89{horn}", channel)
    low = None
    if channel == "PCT" and {"Latitude_P36", "Longitude_P36", "Tb_Ch36V", "Tb_Ch36H"}.issubset(file):
        fields = amsr3_fields(file, "36", channel)
        if all(a.shape == fields["lat"].shape for a in fields.values()):
            low = {"": fields}
    return Scene(horns, metadata_center(file.attrs), instrument, "JAXA AMSR3 L1B", time_utc, low)


def pps_header(file):
    return {key.strip(): value.strip() for key, sep, value in
            (line.partition("=") for line in as_text(file.attrs.get("FileHeader")).split(";")) if sep}


# The specification uses zero-based indexes here. PPS file metadata takes
# precedence when it enumerates the channels.
PPS_CHANNELS = {
    "amsr2": {"S5": ("A", 0, 1), "S6": ("B", 0, 1)},
    "amsr3": {"S6": ("A", 0, 1), "S7": ("B", 0, 1)},
    "gmi": {"S1": ("", 7, 8)},
    "ssmis": {"S4": ("", 0, 1)},
}
PPS_LOW_CHANNELS = {
    "amsr2": ("S4", 0, 1), "amsr3": ("S5", 0, 1),
    "gmi": ("S1", 5, 6), "ssmis": ("S2", 0, 1),
}
PPS_10_CHANNELS = {"amsr2": ("S1", 0, 1), "amsr3": ("S2", 0, 1), "gmi": ("S1", 0, 1)}
PPS_NUMBERED_CHANNELS = re.compile(
    r"(\d+)\)\s*(\d+(?:\.\d+)?)\s*(?:GHz[\s-]*)?([VH])\b",
    re.IGNORECASE,
)


def pps_band_labels(tb, band, nominal_freq=None):
    label = as_text(tb.attrs.get("long_name")) or as_text(tb.attrs.get("LongName"))
    description = PPS_NUMBERED_CHANNELS.findall(label)
    if band in LOW_BANDS and not description:
        description = PPS_NUMBERED_CHANNELS.findall(as_text(tb.attrs.get("LongName")))
    if band in LOW_BANDS and nominal_freq is not None:
        candidates = {}
        for i, freq, pol in description:
            f = float(freq)
            if matches_frequency(f, band):
                candidates.setdefault(pol.upper(), []).append((abs(f - nominal_freq), int(i) - 1))
        match = {pol_key: min(items)[1] for pol_key, items in candidates.items()}
    else:
        match = {pol.upper(): int(i) - 1 for i, freq, pol in description
                 if matches_frequency(float(freq), band)}
    return description, match


def scan_times(group):
    """PPS ScanTime is UTC, one timestamp per row of this swath."""
    clock = group.get("ScanTime")
    names = ("Year", "Month", "DayOfMonth", "Hour", "Minute", "Second")
    if clock is None or not set(names).issubset(clock):
        return None
    # NetCDF dimension scales (nscan*) are not clock columns.
    columns = [hdf_array(clock[k]).ravel() for k in names]
    ms = hdf_array(clock["MilliSecond"]).ravel() if "MilliSecond" in clock else np.zeros_like(columns[0])
    result = np.full(group["Latitude"].shape[0], "NaT", dtype="datetime64[ms]")
    if any(col.size != result.size for col in (*columns, ms)):
        raise ValueError("PPS ScanTime 行数与定位数组不符。")
    rows = np.column_stack((*columns, ms))
    for i in np.flatnonzero(np.isfinite(rows).all(axis=1)):
        row = rows[i]
        year, month, day, hour, minute, second, millis = map(int, row)
        if 0 <= millis < 1000 and 0 <= second <= 60:
            try:
                result[i] = datetime(year, month, day, hour, minute) + timedelta(
                    seconds=second, milliseconds=millis)
            except (ValueError, OverflowError):
                continue
    return result


SEGMENTED = ("gmi", "mwi")


def concat_scenes(scenes):
    """Join ordered GMI or MWI segments, retaining per-scan UTC."""
    first = scenes[0]
    if len(scenes) == 1:
        return first
    if first.instrument.key not in SEGMENTED or any(
            s.instrument.key != first.instrument.key or set(s.horns) != {""} for s in scenes):
        raise ValueError("仅支持同一平台的 GMI 或 MWI 分块拼接。")
    horns = {"": concat_fields([s.horns[""] for s in scenes])}
    low = None
    if all(s.low_horns and "" in s.low_horns for s in scenes):
        low = {"": concat_fields([s.low_horns[""] for s in scenes])}
    return replace(first, horns=horns, low_horns=low)


def concat_fields(fields):
    chunks = [dict(f) for f in fields]
    if any("valid" in c for c in chunks):
        for chunk in chunks:
            if "valid" not in chunk:
                chunk["valid"] = np.ones_like(chunk["lat"], dtype=bool)
    if any(c.keys() != chunks[0].keys() for c in chunks):
        raise ValueError("分块的通道或扫描时间字段不一致。")
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}


def pps_low_pair(key, name, declared, nominal_freq=None):
    if not declared:
        if key in PPS_LOW_CHANNELS:
            group, v, h = PPS_LOW_CHANNELS[key]
            if name == group:
                return {"V": v, "H": h}
        return {}
    pairs = {}
    lower, upper = (36.5, 37.0) if nominal_freq is None else LOW_BANDS[37]
    for i, freq, pol in declared:
        if lower <= float(freq) <= upper:
            pairs.setdefault(float(freq), {})[pol.upper()] = int(i)-1
    complete = [freq for freq, p in pairs.items() if len(set(p.values())) == 2]
    if not complete:
        return {}
    freq = complete[0] if nominal_freq is None else min(complete, key=lambda f: abs(f - nominal_freq))
    return pairs[freq]


def read_pps(file, channel, instrument, time_utc, band=89):
    horns = {}
    horn_deltas = {}
    low = None
    key = "ssmis" if instrument.key in ("f16", "f17", "f18") else instrument.key
    fallback = PPS_CHANNELS.get(key, {})
    nominal_freq = instrument.frequency
    target = nominal_freq
    if band in LOW_BANDS:
        target = band
        groups = PPS_10_CHANNELS if band == 10 else PPS_LOW_CHANNELS
        fallback = {}
        if key in groups:
            group_name, v, h = groups[key]
            fallback[group_name] = ("", v, h)
    selectors = needed_channels(channel)
    for name, group in file.items():
        if not isinstance(group, h5py.Group) or not {"Latitude", "Longitude", "Tc"}.issubset(group):
            continue
        tb = group["Tc"]
        declared, indexes = pps_band_labels(tb, target, nominal_freq if band in LOW_BANDS else None)
        if channel == "COLOR" and declared:
            indexes = pps_low_pair(key, name, declared, nominal_freq)
        if name in fallback and not declared:
            _, v, h = fallback[name]
            indexes = {"V": v, "H": h}
        horn = fallback[name][0] if name in fallback else ""
        needs_horn = band not in LOW_BANDS and key.startswith("amsr")
        main = set(selectors).issubset(indexes) and (not needs_horn or bool(horn))
        candidate_freq = None
        candidate_delta = 0.0
        if main and declared and band in LOW_BANDS:
            candidate_freq = next(float(f) for i, f, pol in declared
                                  if pol.upper() == "H" and int(i)-1 == indexes["H"] and matches_frequency(float(f), band))
            candidate_delta = abs(candidate_freq - nominal_freq)
        pair = pps_low_pair(key, name, declared) if channel == "PCT" else {}
        if pair and (tb.ndim != 3 or tb.shape[:2] != group["Latitude"].shape
                     or tb.shape[:2] != group["Longitude"].shape
                     or not all(0 <= i < tb.shape[2] for i in pair.values())):
            pair = {}
        if not main and not pair:
            continue
        if main and horn in horns:
            prev_delta = horn_deltas[horn]
            if band not in LOW_BANDS or candidate_delta == prev_delta:
                raise ValueError("PPS 文件有多个符合条件的扫描组，无法确定哪组对应目标频段。")
            if candidate_delta > prev_delta:
                main = False
        if not main and not pair:
            continue
        fields = fields_at(group, "Latitude", "Longitude")
        times = scan_times(group)
        if times is not None:
            fields["scan_utc"] = times
        if "Quality" in group and group["Quality"].shape == fields["lat"].shape:
            # GPM L1C keeps calibrated Tc on >=0 cautionary/corrected flags (e.g. 1 sun glint,
            # 4/117/118 warm-load or cold-mirror intrusion corrections); reject <0 errors, 2 RFI, 3 bad geo.
            quality = hdf_array(group["Quality"])
            fields["valid"] = (quality >= 0) & (quality != 2) & (quality != 3)
        if pair:
            # GMI shares S1 navigation and flags between the two bands.
            auxiliary = fields.copy()
            for pol, i in pair.items():
                auxiliary[pol] = cleaned_tb(hdf_array(tb, np.s_[:, :, i]))
            if np.any(np.isfinite(auxiliary["V"]) & np.isfinite(auxiliary["H"]) & auxiliary.get("valid", True)):
                low = {"": auxiliary}
        if not main:
            continue
        for pol in selectors:
            i = indexes[pol]
            if tb.ndim != 3 or tb.shape[:2] != fields["lat"].shape or not 0 <= i < tb.shape[2]:
                raise ValueError(f"PPS {name}/Tc 的扫描或通道维度与产品规格不符。")
            fields[pol] = cleaned_tb(hdf_array(tb, np.s_[:, :, i]))
        horns[horn] = fields
        if band in LOW_BANDS:
            horn_deltas[horn] = candidate_delta
            if candidate_freq is not None:
                instrument = replace(instrument, frequency=candidate_freq)
    if not horns:
        raise ValueError(f"PPS 文件中找不到 {instrument.band(channel)} 所需的定标亮温通道。请选用 1C 产品。")
    return Scene(horns, metadata_center(file.attrs), instrument, "NASA PPS 1C", time_utc, low)


def read_tc_primed(file, channel, instrument, time_utc, band=89):
    horns = {}
    low = None
    selectors = needed_channels(channel)
    nominal_freq = instrument.frequency
    best_low = None
    stems = ("A89.0", "B89.0") if instrument.key in ("amsr2", "amsr3") else (
        "91.665" if instrument.title.startswith("SSMIS") else "89.0",)
    for group in file["passive_microwave"].values():
        if not isinstance(group, h5py.Group):
            continue
        if band in LOW_BANDS:
            for name in group:
                match = re.fullmatch(r"TB_(\d+(?:\.\d+)?)H", name)
                if match and matches_frequency(float(match[1]), band):
                    names = {pol: name[:-1] + pol for pol in selectors}
                    if channel == "COLOR" and not all(
                            k in group and group[k].shape == group[name].shape
                            for k in ("latitude", "longitude", *names.values())):
                        continue
                    freq = float(match[1])
                    delta = abs(freq - nominal_freq)
                    if best_low is None or delta < best_low[0]:
                        best_low = (delta, freq, group, names)
            continue
        if channel == "PCT" and {"latitude", "longitude"}.issubset(group):
            for name in group:
                match = re.fullmatch(r"TB_(\d+(?:\.\d+)?)V", name)
                if not match or not 36.5 <= float(match[1]) <= 37.0:
                    continue
                horizontal = name[:-1]+"H"
                if horizontal in group and group[name].shape == group[horizontal].shape == group["latitude"].shape:
                    fields = fields_at(group, "latitude", "longitude")
                    fields["V"] = cleaned_tb(hdf_array(group[name]))
                    fields["H"] = cleaned_tb(hdf_array(group[horizontal]))
                    low = {"": fields}
                    break
        for stem in stems:
            names = {pol: f"TB_{stem}{pol}" for pol in selectors}
            if not all(name in group for name in names.values()):
                continue
            horn = stem[0] if stem[0] in "AB" else ""
            fields = fields_at(group, "latitude", "longitude")
            fields.update({pol: cleaned_tb(hdf_array(group[name])) for pol, name in names.items()})
            horns[horn] = fields
    if best_low is not None:
        _, freq, group, names = best_low
        fields = fields_at(group, "latitude", "longitude")
        fields.update({pol: cleaned_tb(hdf_array(group[name])) for pol, name in names.items()})
        horns[""] = fields
        instrument = replace(instrument, frequency=freq)
    if not horns:
        raise ValueError(f"TC PRIMED 文件中没有 {instrument.band(channel)} 所需的亮温。")
    center = metadata_center(file.attrs)
    group = file.get("overpass_storm_metadata")
    if center is None and group is not None and {"storm_latitude", "storm_longitude"}.issubset(group):
        coords = [hdf_array(group[key]).item() for key in ("storm_latitude", "storm_longitude")]
        center = metadata_center({"chart_center_latlon": coords})
    return Scene(horns, center, instrument, "NOAA TC PRIMED", time_utc, low)


def find_mwi_channel(frequencies, band, polarizations=None, pol=None):
    frequencies = np.asarray(frequencies, dtype=float)
    low_band = next((key for key in LOW_BANDS if matches_frequency(band, key)), None)
    if low_band is not None:
        lower, upper = LOW_BANDS[low_band]
        mask = (frequencies >= lower) & (frequencies <= upper)
        if polarizations is not None:
            mask &= polarizations == pol
        candidates = np.flatnonzero(mask)
        if candidates.size == 0:
            raise ValueError(f"MWI 文件缺少唯一的 {band:g}{pol or ''} GHz 通道。")
        deltas = np.abs(frequencies[candidates] - band)
        indexes = candidates[np.isclose(deltas, deltas.min(), rtol=0.0, atol=1e-9)]
    else:
        mask = np.isclose(frequencies, band, atol=0.05)
        if polarizations is not None:
            mask &= polarizations == pol
        indexes = np.flatnonzero(mask)
    if indexes.size != 1:
        raise ValueError(f"MWI 文件缺少唯一的 {band:g}{pol or ''} GHz 通道。")
    return indexes[0]


def read_mwi_sdr(file, channel, instrument):
    nominal_freq = instrument.frequency
    bands = file["BandFrequency"][...]
    frequencies = file["ChanFrequency"][...]
    polarizations = np.array([as_text(v).upper() for v in file["ChanPolarization"][...]])
    if channel == "COLOR":
        paired = np.intersect1d(frequencies[polarizations == "V"], frequencies[polarizations == "H"])
        frequencies = np.where(np.isin(frequencies, paired), frequencies, np.nan)
        # Some SDRs round the navigation frequency. Prefer an exact pair when available.
        if any(matches_frequency(f, 37) for f in np.intersect1d(bands, paired)):
            bands = np.where(np.isin(bands, paired), bands, np.nan)
    position = find_mwi_channel(bands, nominal_freq)
    fields = {name: hdf_array(file[key], position)
              for name, key in (("lat", "Latitude"), ("lon", "Longitude"))}
    if channel == "COLOR" and bands[position] in paired:
        frequencies = np.where(frequencies == bands[position], frequencies, np.nan)
    is_low = any(matches_frequency(nominal_freq, key) for key in LOW_BANDS)
    for pol in needed_channels(channel):
        index = find_mwi_channel(frequencies, nominal_freq, polarizations, pol)
        fields[pol] = cleaned_tb(hdf_array(file["BrightnessTemperature"], index))
        if is_low:
            instrument = replace(instrument, frequency=float(frequencies[index]))
    if "QualityFlag" in file:
        # Reject invalid, excluded and degraded observations (bits 0–2).
        fields["valid"] = (file["QualityFlag"][position] & 0b111) == 0
    return Scene({"": fields}, metadata_center(file.attrs), instrument, "NOAA MWI SDR",
                 as_text(file.attrs.get("GranuleStartTime")) or None)


SDR_BLOCK_BYTES = 512
SDR_SCAN_HEADER_BYTES = 360
SDR_IMAGER_SAMPLES = 180
SDR_IMAGE_WORDS = 10  # 20 bytes per Imager Scene.
SDR_FILENAME = re.compile(r"^NPR\.SDRN\.(S[ABC])\.", re.IGNORECASE)
SDR_PLATFORMS = {"SA": "f16", "SB": "f17", "SC": "f18"}


def read_class_sdr(data, name, channel, requested):
    """Decode NOAA CLASS SSMIS SDR Imager Scenes (SDR_f16_information.pdf, pp. 8–11)."""
    if len(data) < 2 * SDR_BLOCK_BYTES or data[2] not in (0, 1) or data[3] != 1:
        raise ValueError("这个 .NS 文件没有 NOAA CLASS SSMIS SDR 文件头。请选择 NPR.SDRN 亮温文件。")
    order = ">" if data[2] == 1 else "<"
    match = SDR_FILENAME.match(name)
    if not match and name.upper().startswith("NPR."):
        raise ValueError("这个 NOAA CLASS 文件名未标明 F16／F17／F18 的 SDR 产品。")
    detected = SDR_PLATFORMS[match[1].upper()] if match else "ssmis"
    instrument = instrument_for(detected, requested)
    nrecords = unpack_from(order + "H", data, 18)[0]
    if not 0 < nrecords < len(data) // SDR_BLOCK_BYTES:
        raise ValueError("SSMIS SDR 文件头的记录数与文件大小不符。")

    rows = []
    time_utc = None
    offset = SDR_BLOCK_BYTES
    for record in range(nrecords):
        if offset + SDR_SCAN_HEADER_BYTES > len(data):
            raise ValueError(f"SSMIS SDR 第 {record + 1} 个扫描块不完整。")
        sync, year, day, _, _ = unpack_from(order + "IIHBB", data, offset)
        if sync != 0x0F0F0F:
            raise ValueError(f"SSMIS SDR 第 {record + 1} 个扫描块的位置不符合文件规格。")

        counts = []
        for n, first, maximum, footprint_count in zip(
            data[offset + 16:offset + 20], (132, 256, 312, 336), (28, 24, 8, 4),
            (SDR_IMAGER_SAMPLES, 90, 60, 30), strict=True,
        ):
            scenes = data[offset + first:offset + first + n]
            if n > maximum or any(count > footprint_count for count in scenes):
                raise ValueError(f"SSMIS SDR 第 {record + 1} 个扫描块的采样数无效。")
            counts.append(scenes)
        imager, environmental, lower, upper = counts
        start = offset + SDR_SCAN_HEADER_BYTES
        # Non-imager records follow the imager data. Environmental scenes
        # alternate between 36 and 18 bytes, starting with the odd layout.
        after_imager = start + 2 * SDR_IMAGE_WORDS * sum(imager)
        end = (after_imager + 36 * sum(environmental[::2]) + 18 * sum(environmental[1::2])
               + 40 * sum(lower) + 28 * sum(upper))
        if end > len(data):
            raise ValueError(f"SSMIS SDR 第 {record + 1} 个扫描块的数据不完整。")
        offset = (end + SDR_BLOCK_BYTES - 1) // SDR_BLOCK_BYTES * SDR_BLOCK_BYTES

        # The imager time field counts milliseconds since UTC midnight.
        if time_utc is None and imager:
            header_start = start - SDR_SCAN_HEADER_BYTES
            milliseconds = unpack_from(order + f"{len(imager)}I", data, header_start + 20)
            first_time = next((ms for ms, n in zip(milliseconds, imager, strict=True)
                               if n and ms < 86_400_000), None)
            if first_time is not None and 1 <= day <= 366:
                midnight = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1)
                time_utc = (midnight + timedelta(milliseconds=first_time)).isoformat()

        for scene_count in imager:
            words = scene_count * SDR_IMAGE_WORDS
            scan = np.frombuffer(data, dtype=order + "i2", count=words, offset=start)
            scan = scan.reshape(scene_count, SDR_IMAGE_WORDS)
            start += 2 * words
            # Scene numbers preserve the native column when a scan is partial.
            locations = scan[:, 2] - 1
            valid = (locations >= 0) & (locations < SDR_IMAGER_SAMPLES)
            row = np.full((SDR_IMAGER_SAMPLES, 4), np.nan)
            row[locations[valid]] = scan[valid][:, [0, 1, 8, 9]]
            rows.append(row)

    if len(data) > offset:
        raise ValueError("SSMIS SDR 文件末尾有超出文件头记录数的数据。")
    if not rows:
        raise ValueError("SSMIS SDR 文件中没有成像扫描。")
    lat, lon, vertical, horizontal = np.moveaxis(np.stack(rows), -1, 0)
    fields = {"lat": lat / 100, "lon": lon / 100}
    # CLASS stores channel 17 (V) and 18 (H) as signed hundredths of Celsius.
    # The documented range also excludes the missing-value sentinel.
    temperatures = {"V": vertical, "H": horizontal}
    for pol in needed_channels(channel):
        raw = temperatures[pol]
        fields[pol] = np.where((-19500 <= raw) & (raw <= 6000), raw / 100 + 273.15, np.nan)
    return Scene({"": fields}, None, instrument, "NOAA CLASS SSMIS SDR", time_utc)


def read_hdf_scene(file, channel, requested, band=89):
    if "passive_microwave" in file:
        header = file["overpass_metadata"]
        observed = {name: header[name][...] for name in ("instrument_name", "platform_name", "time")
                    if name in header}
        detected = metadata_sensor(observed.get("instrument_name"), observed.get("platform_name"))
        if detected is None and as_text(observed.get("instrument_name")):
            raise ValueError(f"TC PRIMED 仪器暂不支持：{as_text(observed['instrument_name'])}")
        seconds = float(as_text(observed.get("time")) or "nan")
        time_utc = datetime.fromtimestamp(seconds, timezone.utc).isoformat() if np.isfinite(seconds) else None
        instrument = instrument_for(detected, requested, time_utc, band=band)
        return read_tc_primed(file, channel, instrument, time_utc, band)
    if {"BandFrequency", "ChanFrequency", "ChanPolarization", "BrightnessTemperature"}.issubset(file):
        return read_mwi_sdr(file, channel, instrument_for("mwi", requested, band=band))
    if (any(f"Latitude_P89{horn}" in file and
            any(f"Tb_Ch89{horn}{pol}" in file for pol in ("H", "V")) for horn in ("A", "B"))
            or (band in LOW_BANDS and any(k in file for k in ("Tb_Ch10H", "Tb_Ch36H")))):
        return read_amsr3_l1b(file, channel, instrument_for("amsr3", requested, band=band), band)
    header = pps_header(file)
    is_pps = any(isinstance(group, h5py.Group) and "Tc" in group for group in file.values())
    if is_pps:
        detected = metadata_sensor(header.get("InstrumentName"), header.get("SatelliteName"))
        if detected is None and header.get("InstrumentName"):
            raise ValueError(f"PPS 仪器暂不支持：{header['InstrumentName']}")
        time_utc = header.get("StartGranuleDateTime")
        instrument = instrument_for(detected, requested, time_utc, band=band)
        return read_pps(file, channel, instrument, time_utc, band)
    datasets = {}

    def index_dataset(path, item):
        if isinstance(item, h5py.Dataset):
            datasets.setdefault(path.rsplit("/", 1)[-1], path)

    file.visititems(index_dataset)
    if (any(f"Latitude of Observation Point for 89{horn}" in datasets for horn in ("A", "B"))
            or (band in LOW_BANDS and any(k.startswith("Brightness Temperature (") for k in datasets))):
        return read_jaxa(file, datasets, channel, instrument_for("amsr2", requested, band=band), band)
    if band in LOW_BANDS:
        raise ValueError(f"该文件没有可识别的 {band} GHz H 亮温和扫描定位数组。")
    raise ValueError("这个文件没有可识别的原始 89/91 GHz 亮温和扫描定位数组。请检查下载的产品类型。")


def read_scene(path, channel, requested="auto", *, band=89):
    if band not in (89, 91, 37, 10):
        raise ValueError("请选择 89、91、37 或 10 GHz。")
    if band in LOW_BANDS:
        if path.name.lower().endswith((".ns", ".ns.gz")):
            reason = NO_SSMIS_10 + "。" if band == 10 else ""
            raise ValueError(reason + "NOAA CLASS .NS 仅支持 91 GHz 成像，请改用 PPS 1C 或 TC PRIMED 文件。")
        requested = sensor_key(requested)
        if band == 10 and requested in SSMIS_KEYS:
            raise ValueError(NO_SSMIS_10)
        if channel != "H" and not (band == 37 and channel == "COLOR"):
            raise ValueError("10 GHz 仅支持 H 极化，37 GHz 仅支持 H 极化或 37COLOR。")
    elif channel == "COLOR":
        raise ValueError("COLOR 仅支持 37 GHz。")
    if path.suffix.lower() == ".ns":
        return read_class_sdr(path.read_bytes(), path.name, channel, requested)
    if path.name.lower().endswith(".ns.gz"):
        with gzip.open(path, "rb") as zipped:
            return read_class_sdr(zipped.read(), path.stem, channel, requested)
    if path.suffix.lower() == ".npz":
        return read_npz_scene(path, channel, requested, band)
    if path.suffix.lower() == ".gz":
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "swath.h5"
            with gzip.open(path, "rb") as zipped, source.open("wb") as output:
                copyfileobj(zipped, output)
            with h5py.File(source, "r") as file:
                return read_hdf_scene(file, channel, requested, band)
    with h5py.File(path, "r") as file:
        return read_hdf_scene(file, channel, requested, band)
