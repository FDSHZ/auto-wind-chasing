import gzip
from contextlib import redirect_stderr
import io
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from unittest.mock import Mock, patch
import zipfile

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ascat_nrt as a
import dvorak_dt as dt
import center_fix
import dvorak_plot as plot
import dvorak_rules as rules
import hsd_inputs as hsd


def fixture(version, records):
    def words(*values):
        return struct.pack(">"+"I"*len(values), *values)

    def name(text):
        return words(len(text))+text.encode()+b"\0"*(-len(text) % 4)

    def header(base):
        dims = words(10, 1)+name("row")+words(0 if records else 2)
        start = b"CDF"+bytes([version])+words(2 if records else 0)+dims+words(0, 0, 11, 2)
        attrs = (words(12, 3)+name("scale_factor")+words(5, 1)+struct.pack(">f", .5)
                 +name("add_offset")+words(4, 1, 1)+name("_FillValue")+words(4, 1, 999))
        def variable(key, meta, offset):
            return (name(key)+words(1, 0)+meta+words(4, 4 if records else 8)
                    +struct.pack(">I" if version == 1 else ">Q", base+offset))
        return (start+variable("wind_speed", attrs, 0)
                +variable("wvc_quality_flag", words(0, 0), 4 if records else 8))

    payload = words(10, 512, 999, 131072) if records else words(10, 999, 512, 131072)
    return header(len(header(0)))+payload


class NetCDF(unittest.TestCase):
    def test_classic_and_records(self):
        for version in (1, 2):
            for records in (True, False):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as archive:
                    archive.writestr("orbit.nc.gz", gzip.compress(fixture(version, records)))
                fields = a.read_nc(buf.getvalue())
                np.testing.assert_allclose(fields["wind_speed"][0], [6, np.nan])
                flags = fields["wvc_quality_flag"][0]
                self.assertEqual(flags.dtype.kind, "i")
                np.testing.assert_array_equal(flags, [512, 131072])

    def test_hdf(self):
        buf = io.BytesIO()
        with h5py.File(buf, "w") as h:
            dataset = h.create_dataset("wind_speed", data=[10, 11])
            dataset.attrs.update(scale_factor=.1, missing_value=11)
        np.testing.assert_allclose(a.read_nc(buf.getvalue())["wind_speed"][0], [1, np.nan])

    def test_flags(self):
        flags = np.array([0, 512, 512, 16384, 32768, 65536, 131072, -1])
        attrs = dict(flag_masks=flags[2:-1], _FillValue=-1,
                     flag_meanings="rain_detected over_ice over_land variational_qc_fails knmi_qc_fails")
        reject, rain, _ = a.quality(flags, attrs, np.array([10, 10, 25, 10, 10, 10, 10, 10]))
        self.assertEqual(reject.tolist(), [False, False]+[True]*6)
        self.assertEqual(rain[:3].tolist(), [False, True, True])

    def test_direction_and_hemisphere(self):
        angle = np.arange(0, 360, 5)
        for sign in (-1, 1):
            direction = 90-angle-sign*107
            x, y = 50*np.cos(np.radians(angle)), 50*np.sin(np.radians(angle))
            for name, offset in (("to", 0), ("from", 180)):
                u, v = a.wind_components(10., direction+offset, dict(standard_name=f"wind_{name}_direction"))
                fit = a.solve_center(x, y, u, v, lat=15*sign)
                self.assertEqual(fit.confidence, "high")
                self.assertLess(np.hypot(*fit.center), 2)
        self.assertLess(a.wind_components(10, 90, {"long_name": "wind from"})[0], 0)

    def test_barbs(self):
        for north in (True, False):
            draw = Mock()
            plot.barb(draw, 0, 0, 0, -65*1852/3600, north, "white")
            self.assertEqual(draw.line.call_args_list[0].args[0][1], (0., -21.))
            self.assertEqual(draw.line.call_count, 3)
            self.assertEqual(draw.polygon.call_args.args[0][1][0] > 0, north)


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.now = rules.instant("2024-09-06T00:00Z")
        self.args = SimpleNamespace(storm="test", history_file=None, center=[15, 140],
                                    search=50, ascat_hours=5.)

    def test_query_cache_window_and_expiry(self):
        box = a.boxes(self.args.center)[0]
        shifted = a.boxes([15.1, 140.1])[0]
        with (patch.dict(a._QUERY_CACHE, clear=True), patch.object(a.time, "monotonic", return_value=0) as clock,
              patch.object(a, "request", return_value='{"features":[]}') as request):
            self.assertEqual(a.query(self.now, 5, box), [])
            clock.return_value = 899
            self.assertEqual(a.query(self.now+rules.HOUR/6, 5, shifted), [])
            request.assert_called_once()
            clock.return_value = 900
            a.query(self.now, 5, box)
            self.assertEqual(request.call_count, 2)
            a.query(self.now+rules.HOUR, 5, box)
            a.query(self.now, 3, box)
            a.query(self.now, 5, a.boxes([17, 142])[0])
            self.assertEqual(request.call_count, 5)

    def test_token_lifetime(self):
        pair, other = ("key", "secret"), ("key", "other")
        with patch.dict(a._TOKEN_CACHE, clear=True), patch.object(
                a.time, "monotonic", return_value=10) as clock, patch.object(
                a, "request", side_effect=['{"access_token":"one","expires_in":120}',
                                          '{"access_token":"two"}', '{"access_token":"new"}']) as req:
            self.assertEqual(a.authorize(pair), "one")
            self.assertEqual(a.authorize(other), "two")
            self.assertEqual(a._TOKEN_CACHE[other], ("two", 610))
            clock.return_value = 69
            self.assertEqual(a.authorize(pair), "one")
            clock.return_value = 70
            self.assertEqual(a.authorize(pair), "new")
            self.assertEqual(req.call_count, 3)

    def test_unauthorized_retry_once(self):
        pair = ("key", "secret")
        denied = HTTPError("", 401, "", {}, None)
        for second, reason in [(b"data", "insufficient_coverage"), (denied, "network_or_data_error")]:
            with self.subTest(reason=reason), patch.dict(a._TOKEN_CACHE, clear=True), patch.object(
                    a, "credentials", return_value=pair), patch.object(
                    a, "request", side_effect=['{"access_token":"old"}', '{"access_token":"new"}']), patch.object(
                    a, "candidates", return_value=[("metopb", (self.now,)*3)]), patch.object(
                    a, "download", side_effect=[denied, second]) as get, patch.object(
                    a, "read_nc"), patch.object(a, "analyze", return_value=None):
                self.assertEqual(a.retrieve(self.now, self.args.center), (None, reason))
                self.assertEqual([c.args[1] for c in get.call_args_list], ["old", "new"])
                self.assertEqual(pair in a._TOKEN_CACHE, second is not denied)

    def test_shifted_ocean_core_with_missing_winds(self):
        theta = np.arange(96)*360/96
        lat, lon = hsd.xy_to_latlon(70+40*np.cos(np.radians(theta)),
                                   40*np.sin(np.radians(theta)), *self.args.center)
        flags = np.zeros(96, dtype=int)
        attrs = dict(flag_masks=np.array([1, 2]), flag_meanings=np.array([b"over_land over_ice"]))
        fields = {"lat": (lat, {}), "lon": (lon, {}),
                  "wind_speed": (np.where(np.arange(96)%4 == 0, 32., np.nan), {}),
                  "wind_dir": ((90-theta-107)%360, {}), "wvc_quality_flag": (flags, attrs)}
        scene = a.analyze(fields, self.args.center, 95, self.now)
        np.testing.assert_allclose(scene["fit"].center, (70, 0), atol=3)
        self.assertTrue(scene["strong"])
        flags[1::4], flags[2::4], flags[3::4] = 1, 2, 1
        self.assertFalse(a.analyze(fields, self.args.center, 95, self.now)["strong"])

    def test_cf_array_attributes(self):
        units = np.array([b"hours since 2024-09-05 00:00:00 UTC"])
        fields = {"time": (np.array([23., 25.]), dict(units=units))}
        self.assertEqual(a.observed_time(fields, np.ones((2, 3), bool), None), self.now)
        attrs = dict(flag_masks=np.array([4]), flag_meanings=np.array([b"heavy_rain"]))
        reject, _, qc = a.quality(np.array([0, 4]), attrs, np.ones(2))
        self.assertEqual(reject.tolist(), [False, True])
        self.assertEqual(qc["flag_meanings"], "heavy_rain")

    def test_quoted_credentials_and_comments(self):
        content = """  export EUMETSAT_KEY='test#key' # comment
export EUMETSAT_SECRET = "test secret" # comment"""
        with patch.dict(a.os.environ, EUMETSAT_KEY="", EUMETSAT_SECRET=""), patch.object(
                a.Path, "is_file", return_value=True), patch.object(a.Path, "read_text", return_value=content):
            self.assertEqual(a.credentials(), ("test#key", "test secret"))

    def test_dateline(self):
        for lon in (179.9, -179.9):
            boxes = a.boxes((12, lon))
            self.assertEqual(len(boxes), 2)
            self.assertEqual((boxes[0][2], boxes[1][0]), (180, -180))
            item = dict(id="same", properties=dict(date=self.now.isoformat()))
            with patch.object(a, "query", return_value=[item]) as query:
                self.assertEqual(len(a.candidates(self.now, (12, lon), 5)), 1)
                self.assertEqual(query.call_count, 2)

    def test_invalid_cli(self):
        for extra in (["--local", "path"], ["--local", "path", "--utc", "2024-09-06"],
                      ["--band", "7"], ["--ascat-hours", "nan"], ["--ascat-hours", "0"]):
            argv = ["dt", "--ascat-fix", "--center", "15", "140", *extra]
            with patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                dt.main()

    def test_actual_overpass_order(self):
        hour = rules.HOUR
        first = (self.now, self.now-hour, self.now+hour)
        second = tuple(t+hour/2 for t in first)
        scenes = [dict(when=self.now+gap*hour, strong=False, summary=dict(confidence="high"))
                  for gap in (.6, .1)]
        with patch.object(a, "credentials", return_value=(Mock(), Mock())), patch.object(
                a, "authorize"), patch.object(a, "candidates", return_value=[("metopb", first), ("metopc", second)]), patch.object(
                a, "download"), patch.object(a, "read_nc"), patch.object(a, "analyze", side_effect=scenes):
            scene, reason = a.retrieve(self.now, self.args.center)
            self.assertIsNone(reason)
            self.assertEqual(scene["summary"]["platform"], "Metop-C")

    def test_recenter_at_observation_time(self):
        target = [15.2, 140.1]
        center_at = Mock(return_value=target)
        scene = dict(when=self.now-rules.HOUR/2, strong=False, summary=dict(confidence="high"))
        with (patch.object(a, "credentials", return_value=("key", "secret")),
              patch.object(a, "authorize"), patch.object(a, "download"), patch.object(a, "read_nc"),
              patch.object(a, "candidates", return_value=[("metopb", (self.now,)*3)]),
              patch.object(a, "analyze", return_value=scene) as analyze):
            self.assertEqual(a.retrieve(self.now, self.args.center, center_at=center_at), (scene, None))
        center_at.assert_called_once_with(-.5)
        self.assertEqual([call.args[1] for call in analyze.call_args_list], [self.args.center, target])

    def test_missing_and_auth_error(self):
        with patch.object(a, "credentials", return_value=("", "")), patch.object(a, "authorize") as auth:
            self.assertEqual(a.retrieve(self.now, self.args.center), (None, "missing_credentials"))
            auth.assert_not_called()
        with patch.object(a, "credentials", return_value=(Mock(), Mock())), patch.object(
                a, "authorize", side_effect=ValueError()):
            self.assertEqual(a.retrieve(self.now, self.args.center), (None, "network_or_data_error"))

    def test_gap_and_intensity(self):
        n = 36
        theta = np.arange(n)*10
        def fields(lat):
            return {"lat": (lat+.4*np.sin(np.radians(theta)), {}),
                    "lon": (140+.4*np.cos(np.radians(theta)), {}),
                    "wind_speed": (np.full(n, 30.), {}),
                    "wind_dir": ((90-theta-107) % 360, {}),
                    "wvc_quality_flag": (np.where(theta < 100, 65536, 0), {})}
        times = (self.now,)*3
        with patch.object(a, "credentials", return_value=(Mock(), Mock())), patch.object(
                a, "authorize"), patch.object(a, "candidates", return_value=[("metopb", times), ("metopc", times)]), patch.object(
                a, "download") as get, patch.object(a, "read_nc", side_effect=[fields(30), fields(15)]):
            scene, reason = a.retrieve(self.now, self.args.center)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(scene["summary"]["platform"], "Metop-C")
            self.assertEqual(reason, "storm_too_strong")

    def test_history_and_advection(self):
        rows = [dict(utc="2024-09-05T18:00Z", FT=4., center=[15, 130])]
        summary = dict(overpass_utc="2024-09-05T23:00Z", raw_center=[15, 140], confidence="high")
        with patch.object(rules, "load_history", return_value=(None, rows)), patch.object(
                a, "retrieve", return_value=({"summary": summary}, None)) as get:
            result = center_fix.ascat_fix(self.args, self.now.isoformat())
            self.assertEqual(result, dict(used=False, reason="storm_too_strong"))
            get.assert_not_called()
            rows.append(dict(utc="2024-09-05T19:00Z", FT=3.5, center=[15, 130]))
            result = center_fix.ascat_fix(self.args, self.now.isoformat())
            self.assertEqual(result["motion"], "capped")
            self.assertEqual(result["speed_kmh"], 65)
            self.assertGreater(result["advected_center"][1], 140)
            self.assertAlmostEqual(get.call_args.args[3], 50*hsd.NMI_KM)
