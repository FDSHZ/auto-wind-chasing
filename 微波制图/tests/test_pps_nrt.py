import base64
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
from urllib.error import HTTPError

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "自动德法"))
import hsd_inputs
import microwave_hd
import pps_nrt as p

UTC = timezone.utc
REF = datetime(2026, 1, 1, 12, tzinfo=UTC)
TLE = """1 39574U 14009C   26001.50000000  .00000000  00000-0  00000-0 0  9990
2 39574  65.0000 280.0000 0000000   0.0000   0.0000 15.50000000000000"""
FIRST = "1C.GPM.GMI.20260101-S115500-E115959.000001.V07A.RT-H5"
SECOND = "1C.GPM.GMI.20260101-S120000-E120459.000002.V07A.RT-H5"
MISS = "1C.GPM.GMI.20260101-S121000-E121459.000002.V07A.RT-H5"


def fixture(path, lat, hour, minute):
    with h5py.File(path, "w") as f:
        g = f.create_group("S1")
        g["Latitude"] = np.broadcast_to(np.array([[lat], [lat+0.04]]), (2, 5))
        g["Longitude"] = np.tile(np.arange(-2, 3)*0.04, (2, 1))
        g["Tc"] = np.full((2, 5, 9), 250.)
        clock = g.create_group("ScanTime")
        for name, value in zip(("Year", "Month", "DayOfMonth", "Hour", "Minute", "MilliSecond"),
                               (2026, 1, 1, hour, minute, 123)):
            clock[name] = [value, value]
        clock["Second"] = [1, 2]


class NRT(unittest.TestCase):
    def test_color_search_requires_coincident_finite_channels(self):
        for width, expected in ((100, 75), (200, 90), (500, 100)):
            _, channel, radius = p.search_settings((0, 0), "auto", 37, "COLOR", width)
            self.assertEqual((channel, radius), ("COLOR", expected))
        path = self.cache / SECOND
        fixture(path, 0., 12, 0)
        scene = microwave_hd.read_scene(path, "COLOR", "gmi", band=37)
        fields = scene.horns[""]
        fields["V"][0], fields["H"][1] = np.nan, np.nan
        upper = REF + timedelta(minutes=1)
        self.assertIsNone(p.measured(scene, (0, 0), channel, REF, upper))
        fields["V"][0, 2] = 255.
        self.assertEqual(p.measured(scene, (0, 0), channel, REF, upper)[0], 0.)

    def test_color_online_center_reopens_high_band(self):
        fixture(self.cache/SECOND, 0., 12, 0)
        with h5py.File(self.cache/SECOND, "r+") as f:
            f["S1/Tc"][...] = np.arange(9)+180.
        argv = ["hd", "--nrt", "--utc", REF.isoformat(), "--center", "0", "0", "--auto-center",
                "--cache", str(self.cache), "--channel", "37COLOR", "--out", str(self.cache/"chart.png")]
        with (patch.object(sys, "argv", argv), patch.object(p, "listing", return_value=[SECOND]),
              patch.object(p, "load_tles", return_value={}), patch.object(p, "pps_open", side_effect=AssertionError),
              patch("mw_center.find_mw_center", return_value=None) as find,
              patch.object(microwave_hd, "render_native", return_value={}) as render,
              redirect_stdout(io.StringIO()) as output):
            microwave_hd.main()
        high = find.call_args.args[0]
        self.assertEqual(high.instrument.frequency, 89.)
        np.testing.assert_array_equal(high.horns[""]["V"], 187.)
        np.testing.assert_array_equal(high.low_horns[""]["H"], 186.)
        swath = render.call_args.args[0][0]
        np.testing.assert_array_equal(swath.tb, 185.)
        np.testing.assert_array_equal(swath.tb_h, 186.)
        self.assertIsNone(json.loads(output.getvalue())["range"])

    def test_width_search_radius(self):
        for band in (89, 91, 37, 10):
            for width, high_radius in ((100, 75), (160, 75), (240, 108), (300, 135),
                                       (350, 150), (1000, 150), (1400, 150)):
                with self.subTest(band=band, width=width):
                    _, channel, radius = p.search_settings((0, 0), "auto", band, "PCT", width)
                    low = band in (10, 37)
                    self.assertEqual(channel, "H" if low else "PCT")
                    self.assertEqual(radius, min(100, high_radius) if low else high_radius)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)

    def test_low_band_directory_and_distance(self):
        for sensor in ("ssmis", "f16", "f17", "f18"):
            with self.assertRaisesRegex(ValueError, "SSMIS 无 10 GHz 通道"):
                p.fetch_overpass((0, 0), sensor=sensor, band=10, cache=self.cache)
        for band, width in ((10, 600), (37, 500)):
            with (patch.object(p, "listing", return_value=[SECOND]) as listing,
                  patch.object(p, "load_tles", return_value={}), patch.object(p, "pps_open", side_effect=AssertionError)):
                args = dict(utc=REF.isoformat(), cache=self.cache, width_km=width, band=band)
                fixture(self.cache/SECOND, 1.0, 12, 0)
                with self.assertRaisesRegex(ValueError, "覆盖中心"):
                    p.fetch_overpass((0, 0), **args)
                self.assertEqual(call("SSMIS/") in listing.call_args_list, band == 37)
                fixture(self.cache/SECOND, .85, 12, 0)
                result = p.fetch_overpass((0, 0), **args)
                self.assertLess(result.distance_km, 100)
                self.assertEqual(result.scene.instrument.band("H"), "10.65H" if band == 10 else "37H")
                self.assertNotIn("V", result.scene.horns[""])

    def test_low_band_auto_center_reopens_both_segments(self):
        from mw_center import MwFix

        for name, lat in ((FIRST, -.12), (SECOND, -.04)):
            fixture(self.cache/name, lat, 12, 0)
            with h5py.File(self.cache/name, "r+") as f:
                f["S1/Tc"][...] = np.arange(9)+180.
        fix = MwFix((.01, .02), None, "gmi", 2., True, .4, "high", (FIRST, SECOND))
        argv = ["hd", "--nrt", "--utc", REF.isoformat(), "--center", "0", "0", "--auto-center",
                "--cache", str(self.cache), "--band", "10", "--out", str(self.cache/"chart.png")]
        with (patch.object(sys, "argv", argv), patch.object(p, "listing", return_value=[FIRST, SECOND]),
              patch.object(p, "load_tles", return_value={}), patch.object(p, "pps_open", side_effect=AssertionError),
              patch("mw_center.find_mw_center", return_value=fix) as find,
              patch.object(microwave_hd, "exposed_core", side_effect=AssertionError),
              patch.object(microwave_hd, "render_native", return_value={}) as render,
              redirect_stdout(io.StringIO()) as output):
            microwave_hd.main()
        high, guess = find.call_args.args
        self.assertEqual(guess, [0., 0.])
        self.assertEqual(find.call_args.kwargs["files"], [FIRST, SECOND])
        self.assertEqual(high.instrument.frequency, 89.)
        self.assertEqual(high.horns[""]["V"].shape, (4, 5))
        np.testing.assert_array_equal(high.horns[""]["H"], 188.)
        np.testing.assert_array_equal(high.low_horns[""]["H"], 186.)
        swaths, width, center = render.call_args.args[:3]
        self.assertEqual((width, center), (600, fix.center))
        np.testing.assert_array_equal(swaths[0].tb, 181.)
        stats = json.loads(output.getvalue())
        self.assertEqual(stats["center_source"], "mw_fix")
        self.assertFalse(stats["exposed_display"])

    def test_auth(self):
        with patch.object(p, "ROOT", self.cache/"project"), patch.dict(p.os.environ, {}, clear=True), \
                patch.object(p.netrc, "netrc") as net, patch.object(p, "urlopen") as send:
            net.return_value.hosts = {}
            with self.assertRaisesRegex(ValueError, ".env"):
                p.pps_email()
            net.return_value.hosts = {p.HOST: ("Net@example.invalid", "", "")}
            self.assertEqual(p.pps_email(), "net@example.invalid")
            (self.cache/".env").write_text("PPS_EMAIL='File@example.invalid'", encoding="utf-8")
            self.assertEqual(p.pps_email(), "file@example.invalid")
            p.os.environ["PPS_EMAIL"] = "Env@example.invalid"
            p.pps_open("/text/1C/")
            token = send.call_args.args[0].get_header("Authorization")
            self.assertEqual(base64.b64decode(token.split()[1]), b"env@example.invalid:env@example.invalid")

    def test_export_and_comments(self):
        with patch.object(p, "ROOT", self.cache/"project"), patch.dict(p.os.environ, {}, clear=True):
            for entry in ('"A#B@example.invalid"', "'A#B@example.invalid'", "A@example.invalid"):
                (self.cache/".env").write_text(f" export PPS_EMAIL = {entry}# note", encoding="utf-8")
                self.assertEqual(p.pps_email(), "a#b@example.invalid" if "#" in entry else "a@example.invalid")

    def test_missing_or_stale_tle_limits_downloads(self):
        orbit = p.parse_tles(TLE)[39574]
        full = [p.Granule(key, key, REF, REF+timedelta(minutes=100), "")
                for key in ("amsr3", "f18", "mwi")]
        short = [p.Granule(str(i), "mwi", REF+timedelta(minutes=i*10),
                           REF+timedelta(minutes=i*10+10), "") for i in range(6)]
        for age in (None, -8, 8, 7+1/1440):
            orbits = {} if age is None else {
                key: replace(orbit, epoch=REF+timedelta(days=age)) for key in p.SATELLITES.values()}
            with (self.subTest(age=age), patch.object(p, "load_tles", return_value=orbits),
                  patch.object(p, "find_granules", return_value=full+short[::-1]),
                  patch.object(p, "download", side_effect=OSError) as download,
                  patch.object(p, "closest", side_effect=AssertionError)):
                with self.assertRaises(ValueError):
                    p.fetch_overpass((0, 0), utc=REF.isoformat(), cache=self.cache)
                self.assertEqual([c.args[0] for c in download.call_args_list], short[:3])

        # The age is relative to REF, even for a clipped orbit starting earlier.
        item = replace(full[0], start=REF-timedelta(minutes=99), end=REF+timedelta(minutes=1))
        orbits = {p.SATELLITES["amsr3"]: replace(orbit, epoch=REF+timedelta(days=7))}
        with patch.object(p, "closest", return_value=(0, REF)):
            self.assertEqual(p.candidates([item], orbits, (0, 0), REF, REF-timedelta(minutes=1), item.end),
                             [[item]])

    def test_mwi_boundary_join(self):
        names = [f"1C.WSFM1.MWI.20260101-{span}.V08A.RT-NC"
                 for span in ("S115000-E115959", "S120000-E120959")]
        left, right = map(p.parse_granule, names)
        self.assertFalse(p.adjacent(left, p.parse_granule(SECOND)))
        for name, lat, hour, minute in zip(names, (-.12, -.04), (11, 12), (59, 0)):
            fixture(self.cache/name, lat, hour, minute)
            with h5py.File(self.cache/name, "r+") as file:
                file.move("S1", "S6")
                file["S6/Tc"].attrs["LongName"] = np.bytes_("1) 89 GHz V-Pol\n and 2) 89 GHz H-Pol")
        orbit = p.parse_tles(TLE)[39574]
        with patch.object(p, "closest", side_effect=[(3000, REF), (0, REF)]):
            groups = p.candidates([left, p.parse_granule(FIRST), right], {59481: orbit},
                                  (0, 0), REF, left.start, right.end)
            self.assertIn([left, right], groups)
        with patch.object(p, "listing", return_value=names), patch.object(p, "load_tles", return_value={}):
            hit = p.fetch_overpass((0, 0), sensor="mwi", utc=REF.isoformat(), cache=self.cache)
        self.assertEqual(hit.scene.instrument.key, "mwi")
        self.assertEqual([path.name for path in hit.paths], names)
        self.assertEqual(hit.scene.horns[""]["scan_utc"].shape, (4,))

    def test_midnight_and_windows(self):
        item = p.parse_granule("1C.F17.SSMIS.20260101-S235800-E000200.V07.RT-H5")
        self.assertEqual(item.end-item.start, timedelta(minutes=4))
        self.assertEqual(item.platform, "f17")
        _, lo, hi = p.time_window(REF.isoformat(), None)
        self.assertEqual(hi-lo, timedelta(hours=6))
        ref, lo, hi = p.time_window("latest", None)
        self.assertEqual((hi, hi-lo), (ref, timedelta(hours=12)))
        with patch.object(p, "pps_open", side_effect=HTTPError("", 404, "", {}, None)):
            self.assertEqual(p.listing("GMI/*20260101*"), [])

    def test_v08_names_and_folders(self):
        for prefix in ("1C", "1C-R"):
            for suffix in ("RT-NC", "NC", "NC4", "RT-H5", "HDF5", "H5"):
                for gzip in ("", ".gz"):
                    name = f"{prefix}.GPM.GMI.XCAL2016-C.20261214-S174630-E175128.V08A.{suffix}{gzip}"
                    item = p.parse_granule(name)
                    self.assertEqual((item.platform, item.orbit), ("gmi", ""))
                    self.assertEqual(item.end - item.start, timedelta(seconds=298))
        for tag, key, folder in (("GOSATGW.AMSR3", "amsr3", "AMSR3"),
                                 ("WSFM1.MWI", "mwi", "WSFM")):
            name = f"1C.{tag}.XCAL2026-V.20260101-S120000-E120959.V08A.RT-NC"
            with patch.object(p, "listing", return_value=[name]) as listing:
                files = p.find_granules(key, REF, REF + timedelta(hours=1))
                listing.assert_called_once_with(folder + "/")
            self.assertEqual(files[0].platform, key)
            self.assertEqual(p.candidates(files, {}, (0, 0), REF, REF, files[0].end), [files])
        self.assertIsNone(p.parse_granule(SECOND.replace("1C.", "1CR.")))
        self.assertIsNone(p.parse_granule(SECOND + ".part"))

    def test_tle_cache_and_j2(self):
        with patch.object(p, "urlopen", side_effect=OSError):
            self.assertEqual(p.load_tles(self.cache), {})
        with patch.object(p, "urlopen", side_effect=[
                io.BytesIO(TLE.encode()), io.BytesIO(TLE.replace("39574", "59481").encode())]) as get:
            orbits = p.load_tles(self.cache)
            self.assertEqual(set(orbits), {39574, 59481})
            self.assertEqual(p.load_tles(self.cache), orbits)
            self.assertEqual(get.call_count, 2)
        orbit = orbits[39574]
        self.assertEqual(orbit.epoch, REF)
        item = p.parse_granule(SECOND)
        # Greenwich sidereal angle is about 281 degrees at this epoch.
        km, when = p.closest(orbit, REF, item.end, (0, -1))
        self.assertLess(km, 120)
        self.assertEqual(when, REF)
        args = (REF, REF-timedelta(minutes=5), item.end)
        self.assertEqual(p.candidates([item], orbits, (80, 90), *args), [])
        self.assertEqual(p.candidates([p.parse_granule(FIRST), item], orbits, (0, -1), *args),
                         [[p.parse_granule(FIRST), item]])

    def test_download(self):
        data = io.BytesIO(b"abc")
        data.headers = {"Content-Length": "3"}
        with patch.object(p, "pps_open", return_value=data) as get:
            path = p.download(p.parse_granule(FIRST), self.cache)
            get.assert_called_once_with("/text/1C/GMI/" + FIRST)
            self.assertEqual(path.read_bytes(), b"abc")
            self.assertFalse(list(self.cache.glob("*.part")))
        short = io.BytesIO(b"bad")
        short.headers = {"Content-Length": "9"}
        with patch.object(p, "pps_open", side_effect=[short, *(OSError("down") for _ in range(4))]) as get, \
                self.assertRaisesRegex(OSError, "可重跑续传"):
            p.download(p.parse_granule(SECOND), self.cache)
        self.assertEqual(get.call_count, 5)
        self.assertFalse((self.cache/SECOND).exists())
        self.assertEqual((self.cache/(SECOND + ".part")).read_bytes(), b"bad")
        self.assertEqual(get.call_args_list[1], call("/text/1C/GMI/" + SECOND, start=3))

    def test_download_range_resume_persist_and_validation_cleanup(self):
        from http.client import IncompleteRead

        class BrokenStream:
            def __init__(self, first, partial, status=200, headers=None):
                self.chunks = [first]
                self.partial = partial
                self.status = status
                self.headers = headers or {}

            def read(self, size=-1):
                if self.chunks:
                    return self.chunks.pop(0)
                raise IncompleteRead(self.partial, 4)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        item = p.parse_granule(FIRST)
        resource = "/text/1C/GMI/" + FIRST
        # 1. Mid-stream IncompleteRead resumes automatically via 206 in the same call.
        tail = io.BytesIO(b"fghi")
        tail.status = 206
        tail.headers = {"Content-Range": "bytes 5-8/9", "Content-Length": "4"}
        first_stream = BrokenStream(b"abc", b"de", headers={"Content-Length": "9"})
        with patch.object(p, "pps_open", side_effect=[first_stream, tail]) as get:
            path = p.download(item, self.cache)
        self.assertEqual(get.call_args_list, [call(resource), call(resource, start=5)])
        self.assertEqual(path.read_bytes(), b"abcdefghi")
        self.assertFalse(list(self.cache.glob("*.part")))

        # 2. Retry exhaustion preserves .part, and next call resumes to completion.
        item2 = p.parse_granule(SECOND)
        resource2 = "/text/1C/GMI/" + SECOND
        part2 = self.cache / (SECOND + ".part")
        with patch.object(p, "pps_open", side_effect=[
                BrokenStream(b"123", b"", headers={"Content-Length": "7"}),
                OSError("net"), OSError("net"), OSError("net"), OSError("net")]) as get:
            with self.assertRaisesRegex(OSError, "可重跑续传"):
                p.download(item2, self.cache)
        self.assertEqual(get.call_count, 5)
        self.assertEqual(part2.read_bytes(), b"123")
        resumed = io.BytesIO(b"4567")
        resumed.status = 206
        resumed.headers = {"Content-Range": "bytes 3-6/7", "Content-Length": "4"}
        with patch.object(p, "pps_open", return_value=resumed) as get:
            path2 = p.download(item2, self.cache)
        get.assert_called_once_with(resource2, start=3)
        self.assertEqual(path2.read_bytes(), b"1234567")
        self.assertFalse(part2.exists())

        # 3. Complete download failing validate removes .part immediately.
        item3 = p.parse_granule(MISS)
        bad_full = io.BytesIO(b"<html>error</html>")
        bad_full.status = 200
        bad_full.headers = {"Content-Length": str(len(b"<html>error</html>"))}
        with patch.object(p, "pps_open", return_value=bad_full), \
                self.assertRaisesRegex(OSError, "HDF5"):
            p.download(item3, self.cache, validate=lambda _: False)
        self.assertFalse((self.cache / MISS).exists())
        self.assertFalse((self.cache / (MISS + ".part")).exists())

        # 4. pps_open sets Range header only when start > 0.
        with patch.object(p, "pps_email", return_value="u@example.invalid"), \
                patch.object(p, "urlopen") as send:
            p.pps_open(resource)
            self.assertIsNone(send.call_args.args[0].get_header("Range"))
            p.pps_open(resource, start=128)
            self.assertEqual(send.call_args.args[0].get_header("Range"), "bytes=128-")

    def test_download_fallback_only_on_404(self):
        item = p.parse_granule(FIRST)
        resource = "/1C/GMI/" + FIRST
        for code in (401, 403, 500):
            with self.subTest(code=code), patch.object(
                    p, "pps_open", side_effect=HTTPError("", code, "", {}, None)) as get:
                with self.assertRaises(HTTPError):
                    p.download(item, self.cache)
                get.assert_called_once_with("/text" + resource)
        data = io.BytesIO(b"abc")
        data.headers = {}
        with patch.object(p, "pps_open", side_effect=[HTTPError("", 404, "", {}, None), data]) as get:
            self.assertEqual(p.download(item, self.cache).read_bytes(), b"abc")
            self.assertEqual(get.call_args_list, [call("/text" + resource), call(resource)])

    def test_platform_filter_and_quality(self):
        for prefix, sensor, folder, group in (
            ("F17.SSMIS", "F17", "SSMIS", "S4"),
            ("GCOMW1.AMSR2", "AMSR2", "AMSR2", "S5"),
        ):
            name = SECOND.replace("GPM.GMI", prefix)
            path = self.cache/name
            fixture(path, 0, 12, 0)
            with h5py.File(path, "r+") as f:
                f.move("S1", group)
                f[group]["Quality"] = np.array([[-1]*5, [118]*5], dtype="i1")
                if sensor == "AMSR2":
                    f.copy(group, "S6")
                    f["S6/Quality"][...] = 0
            with patch.object(p, "listing", return_value=[
                    "/1C/" + folder + "/" + name + "/", SECOND.replace("GPM.GMI", "F16.SSMIS")
            ]) as listing, patch.object(p, "load_tles", return_value={}):
                hit = p.fetch_overpass((0, 0), sensor=sensor, utc=REF.isoformat(), cache=self.cache)
                listing.assert_called_once_with(folder + "/")
                self.assertEqual(hit.paths, [path])
                self.assertEqual(hit.scene.instrument.key, sensor.lower())
                self.assertEqual(hit.distance_km == 0, sensor == "AMSR2")

    def test_real_reader_join_skip_and_render(self):
        left, right = map(p.parse_granule, (FIRST, SECOND))
        self.assertNotEqual(left.orbit, right.orbit)
        self.assertTrue(p.adjacent(left, right))
        self.assertFalse(p.adjacent(right, p.parse_granule(MISS)))
        fixture(self.cache/FIRST, -0.12, 11, 59)
        fixture(self.cache/SECOND, -0.04, 12, 0)
        fixture(self.cache/MISS, 4, 12, 10)
        out = self.cache/"chart.png"
        utc = "2026-01-01T12:12Z"
        with patch.object(p, "listing", return_value=[MISS, SECOND, FIRST]), \
                patch.object(p, "load_tles", return_value={}), \
                patch.object(p, "download", wraps=p.download) as download:
            result = p.fetch_overpass((0, 0), utc=utc, cache=self.cache)
            self.assertEqual(download.call_args_list[0].args[0].name, MISS)
            self.assertEqual([x.name for x in result.paths], [FIRST, SECOND])
            self.assertEqual(result.scene.horns[""]["V"].shape, (4, 5))
            self.assertEqual(result.overpass_utc, "2026-01-01T12:00:02.123Z")
            self.assertEqual(result.distance_km, 0)
            stdout = io.StringIO()
            with patch.object(sys, "argv", ["cli", "--nrt", "--center", "0", "0", "--utc", utc,
                                            "--out", str(out), "--cache", str(self.cache)]), redirect_stdout(stdout):
                microwave_hd.main()
            stats = json.loads(stdout.getvalue())
            self.assertEqual(stats["channel"], "PCT")
            self.assertEqual(stats["files"], [FIRST, SECOND])
            self.assertEqual(stats["overpass_utc"], result.overpass_utc)
            with Image.open(out) as image:
                image.verify()

    def test_cli_invalid(self):
        for extra in ([], ["--center", "0", "0", "--demo"], ["--center", "0", "0", "file.h5"]):
            with patch.object(sys, "argv", ["cli", "--nrt", "--out", "unused", *extra]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                microwave_hd.main()
            self.assertEqual(error.exception.code, 2)

    def test_storms(self):
        def read(url):
            if "targetTc" in url:
                return "[]"
            if url.endswith(".rss"):
                return "<rss>ep0126web.txt io0226web.txt cp0326web.txt</rss>"
            if "abpw" in url:
                return ""
            ident = url.split("/")[-1][:6]
            return f"{ident} (TEST) WARNING POSITION: 011200Z --- NEAR 12.0N 90.0W"
        self.assertEqual(hsd_inputs.active_storms(read, REF)["storms"], [])
        result = hsd_inputs.active_storms(read, REF, disk_only=False)
        self.assertEqual({s["id"] for s in result["storms"]}, {"EP0126", "IO0226", "CP0326"})
        stdout = io.StringIO()
        with patch.object(hsd_inputs, "active_storms", return_value=result) as active, \
                patch.object(sys, "argv", ["cli", "--list-storms"]), redirect_stdout(stdout):
            microwave_hd.main()
        active.assert_called_once_with(disk_only=False)
        self.assertEqual(json.loads(stdout.getvalue()), result)

