"""Offline archive integration, including real HDF5 decoding and UTC selection."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch
from urllib.parse import parse_qs, urlsplit

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent), str(ROOT.parent / "自动德法")]
import hsd_inputs as hsd
import microwave_hd as hd
import mw_archive as archive
import pps_nrt as pps
import zhuifeng

UTC = timezone.utc
REF = datetime(2024, 10, 29, 12, tzinfo=UTC)
HOUR = timedelta(hours=1)
TRACK = hsd.make_track("jma", "2420", "Test", [
    hsd.track_point(t, 0, 130) for t in (REF-6*HOUR, REF+6*HOUR)])
JMA = hsd.normalize_storm_number("2420")
ATCF = hsd.normalize_storm_number("WP222024")
GMI = "1C.GPM.GMI.XCAL2016-V.20241029-S110000-E123000.000003.V08A.nc"
CMR_GMI = GMI.replace("1C.", "1C-R.").replace("V08A.nc", "V07A.HDF5")
DIRECTORY = "/gpmdata/2024/10/29/1C/"


def response(data):
    result = BytesIO(data.encode() if isinstance(data, str) else data)
    result.headers = {}
    return result


def crop(storm="WP222024", sensor="GMI_GPM", time="120000", stage="final"):
    return f"TCPRIMED_v01r01-{stage}_{storm}_{sensor}_031100_20241029{time}.nc"


def crop_data(lat=0):
    buf = BytesIO()
    with h5py.File(buf, "w") as file:
        header = file.create_group("overpass_metadata")
        header["instrument_name"], header["platform_name"] = b"GMI", b"GPM"
        group = file.create_group("overpass_storm_metadata")
        group["storm_latitude"], group["storm_longitude"] = lat, 130
        scan = file.create_group("passive_microwave/S1")
        scan["latitude"], scan["longitude"] = np.mgrid[-.1:.11:.05, 129.9:130.11:.05]
        for name in ("89.0H", "89.0V", "36.64H"):
            scan["TB_" + name] = np.full((5, 5), 235.)
    return buf.getvalue()


def cmr_entry(name=CMR_GMI, lat=0, west=129, east=131):
    rings = []
    for i in (-1, 0, 1):
        a, b = lat+4*i-3, lat+4*i+1
        rings.append([f"{a} {west} {a} {east} {b} {east} {b} {west} {a} {west}"])
    return dict(producer_granule_id=name, polygons=rings, time_start="2024-10-29T11:54:00.000Z",
                time_end="2024-10-29T12:06:00.000Z")


def cmr_page(*entries):
    return response(json.dumps({"feed": {"entry": entries}}))


def orbit_data(lat, when=REF):
    buf = BytesIO()
    with h5py.File(buf, "w") as file:
        group = file.create_group("S1")
        group["Latitude"], group["Longitude"] = np.mgrid[-.1:.11:.05, 129.9:130.11:.05]
        group["Latitude"][...] += lat
        group["Tc"] = np.full((5, 5, 9), 240.)
        clock = group.create_group("ScanTime")
        for key in ("Year", "Month", "DayOfMonth", "Hour", "Minute", "Second", "MilliSecond"):
            value = when.day if key == "DayOfMonth" else getattr(when, key.lower(), 0)
            clock[key] = np.full(5, value)
    return buf.getvalue()


class Archive(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(archive, "urlopen", side_effect=AssertionError("offline")))
        self.enterContext(patch.object(pps, "urlopen", side_effect=AssertionError("offline")))
        self.original_email = pps.pps_email
        self.enterContext(patch.object(pps, "pps_email", return_value="test@example.invalid"))
        self.enterContext(patch.object(hsd, "online_track", return_value=TRACK))
        self.err = self.enterContext(redirect_stderr(StringIO()))

    def fetch(self, **options):
        return archive.fetch_overpass((0, 130), cache=self.cache,
                                      **dict({"utc": REF.isoformat()}, **options))

    def cli(self, *args):
        with (patch.object(sys, "argv", ["hd", "--cache", str(self.cache), *args]),
              patch.object(hd, "render_native", return_value={}), redirect_stdout(StringIO()) as buf):
            hd.main()
        return json.loads(buf.getvalue())

    def test_batch_anchor_and_locked_channel_fallback(self):
        path = self.cache / crop()
        path.write_bytes(crop_data())
        for specs, anchor in ((["all"], (89, "PCT")), (["89H:w", "10H"], (10, "H")),
                              (["37c", "37H"], (37, "COLOR")), (["37H", "89H"], (89, "PCT"))):
            with (self.subTest(specs=specs), patch.object(hd, "fetch_overpass", wraps=hd.fetch_overpass) as fetch,
                  patch.object(archive, "crop_path", wraps=archive.crop_path) as resolve):
                data = self.cli("--storm", "WP222024", "--overpass", path.name, "--utc", archive.iso(REF),
                                "--specs", *specs, "--out-dir", str(self.cache))
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(resolve.call_count, 1)
                self.assertEqual((fetch.call_args.kwargs["band"], fetch.call_args.kwargs["channel"]), anchor)
                self.assertTrue(data["outputs"])
                for output in data["outputs"]:
                    self.assertFalse(output["exposed_display"])
                    self.assertEqual(output["center_source"], "track")
                    self.assertEqual(output["files"], [path.name])
                if specs == ["37c", "37H"]:
                    self.assertEqual([s["band"] for s in data["outputs"]], ["37H"])

    def test_batch_pps_and_track_reuse(self):
        (self.cache / GMI).write_bytes(orbit_data(0))
        with (patch.object(hsd, "replay_track", side_effect=AssertionError("duplicate lookup")),
              patch.object(sys, "stdin", StringIO(json.dumps(TRACK))),
              patch.object(archive, "selected_file", wraps=archive.selected_file) as resolve):
            data = self.cli("--storm", "2420", "--track-stdin", "--overpass", GMI, "--utc", archive.iso(REF),
                            "--specs", "89H:1000p", "37H", "--out-dir", str(self.cache))
            self.assertEqual(resolve.call_count, 1)
            self.assertEqual([s["band"] for s in data["outputs"]], ["89H", "37H"])
            self.assertEqual([s["smooth"] for s in data["outputs"]], [False, False])

    def test_dateline_slerp_and_grace(self):
        track = hsd.make_track("local", "x", "", [
            hsd.track_point(REF-HOUR, 50, 170), hsd.track_point(REF+HOUR, 50, -170)])
        lat, lon = archive.track_center(track, REF)
        self.assertGreater(lat, 50.4)
        self.assertAlmostEqual(abs(lon), 180)
        for sign in (-1, 1):
            self.assertEqual(archive.track_center(track, REF+sign*13*HOUR), (50, -170*sign))
            with self.assertRaisesRegex(ValueError, "12 小时.*UTC.*11:00:00Z.*13:00:00Z"):
                archive.track_center(track, REF+sign*14*HOUR)

    def test_prefixes_and_local_file_named_as_atcf(self):
        for token, folder in (("WP032018", "2018/WP/03"), ("201803W", "2018/WP/03"),
                              ("AL062018", "2018/AL/06"), ("2420", "2024/WP")):
            track, number = archive.load_track(token)
            with (patch.object(archive, "list_keys", return_value=[]) as keys,
                  patch.object(archive, "urlopen", return_value=cmr_page())):
                self.assertEqual(archive.list_overpasses(track, number, cache=self.cache), [])
                self.assertEqual(keys.call_args_list, [call(f"v01r01/{s}/{folder}/")
                                                       for s in ("final", "preliminary")])
        path = self.cache / "WP202024"
        path.write_text("2024-10-29T12:00Z 15 130", encoding="utf-8")
        track, number = archive.load_track(path)
        self.assertIsNone(number)
        self.assertEqual(list(archive.prefixes(track, number, "final")), ["v01r01/final/2024/WP/"])

    def test_jma_and_local_must_match_actual_storm_position(self):
        wrong, right = crop("WP202024"), crop(time="121000")
        for name, lat in ((wrong, 2.70), (right, 2.69)):
            path = self.cache / name
            path.write_bytes(crop_data(lat))
            self.assertEqual(archive.matches_storm(path, (0, 130)), name == right)
        with patch.object(archive, "list_keys", return_value=[]):
            for number in (None, JMA):
                rows = archive.list_overpasses(TRACK, number, cache=self.cache)
                self.assertEqual([r["name"] for r in rows], [right])
                self.assertEqual(self.fetch(track=TRACK, number=number).paths, [self.cache/right])
                with self.assertRaisesRegex(ValueError, "核验"):
                    self.fetch(track=TRACK, number=number, overpass=wrong)

    def test_bdeck_prefilter_rejects_wrong_storm_without_download(self):
        wrong, right = crop("WP232024"), crop("WP222024", time="121000")
        bdeck = {
            "bwp222024.dat": "WP, 22, 2024102912, , BEST, 0, 5N, 1300E, 60, 980, TY\n",
            "bwp232024.dat": "WP, 23, 2024102912, , BEST, 0, 150N, 1450E, 60, 980, TY\n",
        }
        seen = []

        def fake_open(url, timeout=15):
            seen.append(url)
            for name, text in bdeck.items():
                if url.endswith(name):
                    return response(text)
            raise AssertionError(f"unexpected download: {url}")

        keys = [archive.parse_crop(name).key for name in (wrong, right)]
        with (patch.object(archive, "urlopen", side_effect=fake_open),
              patch.object(archive, "list_keys", side_effect=[keys, []])):
            self.assertIs(archive.match_atcf_track("WP222024", TRACK), True)
            self.assertIs(archive.match_atcf_track("WP232024", TRACK), False)
            rows = archive.list_overpasses(TRACK, JMA, cache=self.cache)
        self.assertEqual([r["name"] for r in rows], [right])
        self.assertTrue(all(url.endswith(".dat") for url in seen))

    def test_paginated_xml_instruments_and_band(self):
        sample = "TCPRIMED_v01r01-final_WP032018_AMSR2_GCOMW1_031100_20180323034652.nc"
        self.assertEqual(archive.parse_crop(sample).key, "v01r01/final/2018/WP/03/" + sample)
        prefix = "v01r01/final/2024/WP/22/"
        sensors = ("AMSR2_GCOMW1", "AMSR3_GOSATGW", "GMI_GPM", "MWI_WSFM1",
                   "SSMIS_DMSP-F16", "SSMIS_DMSPF17", "SSMIS_F18", "SSMIS_F19",
                   "env_ERA5", "MHS_NOAA18", "AMSU_A", "ATMS_NPP", "TMI_TRMM", "SSMI_F15")

        def xml(names, next_page=""):
            keys = "".join(f"<Contents><Key>{prefix}{crop(sensor=s)}</Key></Contents>" for s in names)
            return response(f'<ListBucketResult xmlns="urn:s3">{keys}{next_page}</ListBucketResult>')

        with patch.object(archive, "urlopen", side_effect=[
                xml(sensors[:3], "<NextContinuationToken>tok+</NextContinuationToken>"),
                xml(sensors[3:]), xml([])]) as get:
            items = list(archive.crops(TRACK, ATCF, "auto", 89, REF, REF))
            self.assertEqual({c.platform for c in items}, set(archive.PRODUCTS))
            self.assertIn("continuation-token=tok%2B", get.call_args_list[1].args[0])
        with patch.object(archive, "list_keys", return_value=[c.key for c in items]):
            for sensor, band, count in (("auto", 10, 4), ("ssmis", 37, 3), ("f18", 89, 1)):
                self.assertEqual(len(list(archive.crops(TRACK, ATCF, sensor, band, REF, REF))), count)

    def test_nearest_noaa_cache_reuse_default_window_and_override(self):
        names = [crop(time="063000"), crop(time="160000", stage="preliminary")]
        items = [archive.parse_crop(n) for n in names]
        with (patch.object(archive, "list_keys", side_effect=lambda p: [c.key for c in items if c.key.startswith(p)]),
              patch.object(archive, "urlopen", return_value=response(crop_data())) as get):
            result = self.fetch(track=TRACK, number=ATCF)
            self.assertEqual(result.paths, [self.cache/names[1]])
            get.assert_called_once_with(archive.S3 + items[1].key, timeout=60)
        # Cached crop 4 h away (> 30 min) checks remote for closer passes, then falls back cleanly.
        with (patch.object(archive, "list_keys", return_value=[]),
              patch.object(pps, "pps_email", side_effect=ValueError("请配置 PPS_EMAIL"))):
            self.assertEqual(self.fetch(track=TRACK, number=ATCF).paths, result.paths)
        # Cached crop within <= 30 min returns immediately with zero network requests.
        near = crop(time="121500")
        (self.cache / near).write_bytes(crop_data())
        pps.pps_email.reset_mock()
        self.assertEqual(self.fetch(track=TRACK, number=ATCF).paths, [self.cache/near])
        pps.pps_email.assert_not_called()
        with (patch.object(archive, "list_keys", return_value=[]),
              patch.object(pps, "pps_email", side_effect=ValueError("请配置 PPS_EMAIL")),
              self.assertRaisesRegex(ValueError, "TC PRIMED.*PPS_EMAIL")):
            self.fetch(track=TRACK, number=ATCF, window_hours=0.1)

    def test_cli_track_listing_and_selection(self):
        path = self.cache / "路径 文本.csv"
        path.write_text("2024-10-29T12:00Z,0,130", encoding="utf-8")
        (self.cache/crop()).write_bytes(crop_data())
        with patch.object(archive, "list_keys", return_value=[]):
            data = self.cli("--storm", str(path), "--list-overpasses")
        self.assertEqual(data["start"], data["end"])
        self.assertEqual(data["overpasses"][0]["name"], crop())
        self.assertEqual(data["overpasses"][0]["source"], "NOAA TC PRIMED")
        for band, channel in (("89", "PCT"), ("37", "H")):
            stats = self.cli("--storm", "2420", "--overpass", crop(), "--utc", archive.iso(REF),
                             "--sensor", "GMI", "--band", band, "--out-dir", str(self.cache))
            self.assertEqual(stats["source"], "NOAA TC PRIMED")
            self.assertEqual(stats["center_source"], "track")
            self.assertEqual(stats["channel"], channel)
            self.assertIn("2420-Test", stats["output_png"])
            self.assertEqual(stats["center_latlon"], [0., 130.])
        for bad in (["--demo"], ["--list-storms"], ["--nrt"], ["file.nc"], ["--center", "0", "130"]):
            with self.assertRaises(SystemExit):
                self.cli("--storm", "2420", "--utc", archive.iso(REF), "--out", "unused", *bad)

    def test_cmr_listing_tracks_storm_by_slice_and_filters_products(self):
        fast = hsd.make_track("jma", "2420", "Fast", [
            hsd.track_point(REF-HOUR, -6, 130), hsd.track_point(REF+HOUR, 6, 130)])
        f17 = GMI.replace("GPM.GMI", "F17.SSMIS")
        # The storm has already left latitude -6. A whole-track bbox would accept this orbit.
        late = cmr_entry(GMI.replace("000003", "000004"), lat=-6)
        missing = dict(cmr_entry(GMI.replace("000003", "000005")), polygons=[])
        bad = dict(missing, polygons=[["bad"]], time_end="invalid")
        for band in (89, 10):
            page = cmr_page(late, missing, bad, cmr_entry(), cmr_entry(f17))
            with (patch.object(hsd, "online_track", return_value=fast),
                  patch.object(archive, "list_keys", return_value=[]),
                  patch.object(archive, "urlopen", return_value=page) as get):
                rows = self.cli("--storm", "2420", "--list-overpasses", "--band", str(band))["overpasses"]
            get.assert_called_once()
            query = parse_qs(urlsplit(get.call_args.args[0]).query)
            self.assertEqual(query["temporal"], ["2024-10-29T11:00:00Z,2024-10-29T13:00:00Z"])
            self.assertIn("bounding_box", query)
            self.assertEqual(query["page_size"], ["2000"])
            expected = {"GPM_1CGCOMW1AMSR2", "GPM_1CGPMGMI"}
            if band == 89:
                expected.update(f"GPM_1CF{i}SSMIS" for i in (16, 17, 18))
            self.assertEqual(set(query["short_name[]"]), expected)
            self.assertEqual([r["name"] for r in rows], [f17, CMR_GMI] if band == 89 else [CMR_GMI])
            for row in rows:
                self.assertEqual(row["source"], "PPS Research")
                self.assertEqual(row["utc"], "2024-10-29T12:01:00Z")
        pps.pps_email.assert_not_called()
        self.assertFalse(list(self.cache.iterdir()))

    def test_cmr_dateline_split_pagination_and_opposite_hemisphere(self):
        track = hsd.make_track("local", "x", "", [
            hsd.track_point(REF-HOUR, 0, 179), hsd.track_point(REF+HOUR, 0, -179)])
        hit = cmr_entry(west=179, east=-179)
        wrong = cmr_entry(GMI.replace("000003", "000004"), west=-1, east=1)
        first = cmr_page(wrong, *([{}]*1999))
        first.headers["CMR-Hits"] = "2001"
        with (patch.object(archive, "list_keys", return_value=[]),
              patch.object(archive, "urlopen", side_effect=[first, cmr_page(hit), cmr_page(hit)]) as get):
            rows = archive.list_overpasses(track, None, "gmi", cache=self.cache)
        self.assertEqual([r["name"] for r in rows], [CMR_GMI])
        queries = [parse_qs(urlsplit(c.args[0]).query) for c in get.call_args_list]
        self.assertEqual(queries[1]["page_num"], ["2"])
        self.assertNotEqual(queries[0]["bounding_box"], queries[2]["bounding_box"])
        self.assertEqual(queries[0]["short_name[]"], ["GPM_1CGPMGMI"])

    def test_cmr_merges_measured_cache_and_survives_outage(self):
        (self.cache/GMI).write_bytes(orbit_data(0))
        (self.cache/GMI.replace("000003", "000004")).write_bytes(orbit_data(6))
        (self.cache/GMI.replace("000003", "000005")).write_bytes(b"bad")
        other = GMI.replace("000003", "000006")
        with (patch.object(archive, "list_keys", return_value=[]),
              patch.object(archive, "urlopen", side_effect=[cmr_page(cmr_entry(), cmr_entry(other)),
                                                           TimeoutError("timeout")])):
            rows = archive.list_overpasses(TRACK, JMA, cache=self.cache)
            offline = archive.list_overpasses(TRACK, JMA, cache=self.cache)
        self.assertEqual([r["name"] for r in rows], [GMI, other])
        self.assertEqual(offline, rows[:1])
        self.assertEqual(offline[0]["utc"], archive.iso(REF))
        self.assertIn("CMR", self.err.getvalue())
        pps.pps_email.assert_not_called()

    def test_selected_cmr_orbit_cross_version_and_cache_reuse(self):
        args = ["--storm", "2420", "--overpass", CMR_GMI, "--utc", "2024-10-29T12:01Z",
                "--out-dir", str(self.cache)]
        listing = "\n".join(DIRECTORY+n for n in (CMR_GMI, GMI.replace("000003", "000004"), GMI))
        with patch.object(pps, "pps_open", side_effect=[response(listing), response(orbit_data(0))]) as get:
            stats = self.cli(*args)
        self.assertEqual(get.call_args_list, [call("/text"+DIRECTORY, research=True),
                                             call(DIRECTORY+GMI, research=True)])
        self.assertEqual(stats["files"], [GMI])
        self.assertEqual(stats["overpass_utc"], pps.scan_stamp(REF))
        self.assertEqual(stats["source"], "PPS Research")
        pps.pps_email.reset_mock()
        self.assertEqual(self.cli(*args), stats)
        rt = GMI.replace("V08A.nc", "V07A.RT-NC")
        (self.cache/GMI).rename(self.cache/rt)
        self.assertEqual(self.cli(*args)["files"], [rt])
        pps.pps_email.assert_not_called()
        self.assertFalse(list(self.cache.glob("*.part")))

    def test_selected_pps_rejects_mismatch_auth_and_measured_miss_without_fallback(self):
        for options in (dict(sensor="amsr2"), dict(utc=archive.iso(REF+2*HOUR)),
                        dict(band=10, overpass=GMI.replace("GPM.GMI", "F17.SSMIS"))):
            with self.assertRaisesRegex(ValueError, "不符"):
                self.fetch(track=TRACK, **dict({"overpass": GMI}, **options))
        pps.pps_email.assert_not_called()
        with (patch.object(pps, "pps_email", side_effect=ValueError("请配置 PPS_EMAIL")),
              self.assertRaisesRegex(ValueError, "PPS_EMAIL")):
            self.fetch(track=TRACK, overpass=GMI)
        (self.cache/GMI.replace("000003", "000004")).write_bytes(orbit_data(0))
        (self.cache/GMI).write_bytes(orbit_data(1))
        with self.assertRaisesRegex(ValueError, r"实测最近有效像元距台风中心 100\.1 km，超出当前覆盖阈值 75 km.*--width-km"):
            self.fetch(track=TRACK, overpass=CMR_GMI)
        (self.cache/GMI).write_bytes(orbit_data(0, REF+HOUR))
        with self.assertRaisesRegex(ValueError, "无有效"):
            self.fetch(track=TRACK, overpass=GMI)

    def test_selected_pps_midnight_previous_directory_and_dynamic_center(self):
        ref = REF-12*HOUR
        track = hsd.make_track("local", "x", "", [
            hsd.track_point(ref, 0, 130), hsd.track_point(ref+timedelta(minutes=20), 2, 130)])
        requested = CMR_GMI.replace("S110000-E123000", "S000000-E013000")
        actual = GMI.replace("20241029-S110000-E123000", "20241028-S235959-E012959")
        day = DIRECTORY.replace("/29/", "/28/")
        when = ref+timedelta(minutes=20)
        with patch.object(pps, "pps_open", side_effect=[
                response(""), response(day+actual), response(orbit_data(2, when))]) as get:
            hit = self.fetch(track=track, utc=archive.iso(ref), overpass=requested)
        self.assertEqual(get.call_args_list, [call("/text"+DIRECTORY, research=True),
                                             call("/text"+day, research=True), call(day+actual, research=True)])
        self.assertEqual(hit.overpass_utc, pps.scan_stamp(when))
        self.assertAlmostEqual(hit.distance_km, 0)
        with (patch.object(archive, "list_keys", return_value=[]),
              patch.object(archive, "urlopen", return_value=cmr_page())):
            rows = archive.list_overpasses(track, None, cache=self.cache)
        self.assertEqual([r["utc"] for r in rows], [archive.iso(when)])

    def test_selected_midnight_orbit_listed_under_end_date(self):
        ref = REF-12*HOUR
        name = GMI.replace("20241029-S110000-E123000", "20241028-S233000-E010000")
        with patch.object(pps, "pps_open", side_effect=[
                response(""), response(""), response(DIRECTORY+name), response(orbit_data(0, ref))]) as get:
            hit = self.fetch(track=TRACK, utc=archive.iso(ref), overpass=name)
        self.assertEqual(hit.paths, [self.cache/name])
        self.assertEqual(get.call_args_list[-1], call(DIRECTORY+name, research=True))

    def test_selected_recent_pps_nrt_atomic_validation(self):
        when = (datetime.now(UTC)-24*HOUR).replace(hour=12, minute=0, second=0, microsecond=0)
        track = hsd.make_track("local", "x", "", [hsd.track_point(when, 0, 130)])
        requested = CMR_GMI.replace("20241029", when.strftime("%Y%m%d"))
        rt = requested.replace("1C-R.", "1C.").replace("V07A.HDF5", "V08A.RT-NC")
        directory = "/text/1C/GMI/"
        with patch.object(pps, "pps_open", side_effect=[
                response(rt), response(b"incomplete"), response(rt), response(orbit_data(0, when))]) as get:
            with self.assertRaisesRegex(OSError, "HDF5"):
                self.fetch(track=track, utc=archive.iso(when), overpass=requested)
            self.assertFalse(list(self.cache.iterdir()))
            hit = self.fetch(track=track, utc=archive.iso(when), overpass=requested)
        self.assertEqual(get.call_args_list, [call(directory), call(directory+rt)]*2)
        self.assertEqual(hit.source, "PPS NRT")
        self.assertEqual(hit.paths, [self.cache/rt])

    def test_selected_recent_gmi_short_segment_joins_across_seam(self):
        base = (datetime.now(UTC)-24*HOUR).replace(hour=12, minute=0, second=0, microsecond=0)
        day = base.strftime("%Y%m%d")
        left_name = f"1C.GPM.GMI.XCAL2016-V.{day}-S115500-E120000.000003.V08A.RT-NC"
        main_name = f"1C.GPM.GMI.XCAL2016-V.{day}-S120000-E120500.000003.V08A.RT-NC"
        left_time = base - timedelta(seconds=5)
        main_time = base + timedelta(seconds=105)
        track = hsd.make_track("local", "x", "", [hsd.track_point(main_time, 0, 130)])
        directory = "/text/1C/GMI/"
        listing = "\n".join((left_name, main_name))
        with patch.object(pps, "pps_open", side_effect=[
                response(listing), response(orbit_data(0.2, main_time)), response(orbit_data(0, left_time))]) as get:
            hit = self.fetch(track=track, utc=archive.iso(main_time), overpass=main_name)
        self.assertEqual(get.call_args_list, [
            call(directory), call(directory+main_name), call(directory+left_name)])
        self.assertEqual(hit.source, "PPS NRT")
        self.assertEqual(hit.paths, [self.cache/left_name, self.cache/main_name])
        self.assertEqual(hit.overpass_utc, pps.scan_stamp(left_time))
        self.assertAlmostEqual(hit.distance_km, 0)
        pps.pps_email.reset_mock()
        cached = self.fetch(track=track, utc=archive.iso(main_time), overpass=main_name)
        self.assertEqual(cached.paths, [self.cache/left_name, self.cache/main_name])
        self.assertEqual(cached.overpass_utc, pps.scan_stamp(left_time))
        pps.pps_email.assert_not_called()

    def test_directory_midnight_hdf5_orbit_dedup_and_cmr(self):
        old = "1C.F17.SSMIS.XCAL2016-V.20241028-S230000-E004000.000003.V07A.HDF5"
        new = GMI.replace("S110000-E123000", "S001000-E014000")
        second = new.replace("000003", "000004")
        first = DIRECTORY.replace("/29/", "/28/")
        lines = [new.replace("1C.", "1C-R."), new, second, "1C.TMI.20241029-S000000-E010000.nc"]
        ref = REF-12*HOUR
        with (patch.object(pps, "pps_open", side_effect=[response(first+old),
              response("\n".join(DIRECTORY+name for name in lines))]) as get,
              patch.object(archive, "urlopen", side_effect=[response(json.dumps(
                  {"feed": {"entry": [{"producer_granule_id": name}]}})) for name in (old, lines[0])]) as cmr):
            items = archive.research_candidates((0, 130), "auto", 89, ref, ref-HOUR, ref+HOUR)
        self.assertEqual([f.name for f in items], [old, new])
        self.assertEqual(get.call_args_list, [call("/text"+d, research=True) for d in (first, DIRECTORY)])
        queries = [parse_qs(urlsplit(c.args[0]).query) for c in cmr.call_args_list]
        self.assertEqual([q["short_name"][0] for q in queries], ["GPM_1CF17SSMIS", "GPM_1CGPMGMI"])
        self.assertEqual(queries[1]["point"], ["130,0"])
        self.assertEqual(queries[1]["temporal"], ["2024-10-28T23:00:00Z,2024-10-29T01:00:00Z"])

    def test_historical_nrt_cli_research_then_cache(self):
        args = ["--nrt", "--utc", REF.isoformat(), "--center", "0", "130", "--channel", "PCT",
                "--out", str(self.cache/"test.png")]
        with (patch.object(pps, "fetch_overpass", side_effect=AssertionError),
              patch.object(archive, "cmr_names", return_value={GMI}),
              patch.object(pps, "pps_open", side_effect=[response(DIRECTORY+GMI), response(orbit_data(0))]) as get):
            stats = self.cli(*args)
            self.assertEqual(stats["source"], "PPS Research")
            self.assertEqual(stats["files"], [GMI])
            self.assertEqual(get.call_args_list[-1], call(DIRECTORY+GMI, research=True))
        self.assertEqual(self.cli(*args), stats)

    def test_recent_nrt_first_then_research(self):
        when = datetime.now(UTC)-HOUR
        with (patch.object(pps, "fetch_overpass", side_effect=[1, ValueError("没有文件")]) as nrt,
              patch.object(archive, "research_overpass", return_value=2) as research):
            self.assertEqual(self.fetch(utc=when.isoformat()), 1)
            research.assert_not_called()
            self.assertEqual(self.fetch(utc=when.isoformat()), 2)
            self.assertEqual(nrt.call_count, 2)
            research.assert_called_once()

    def test_latest_still_queries_new_listings(self):
        with (patch.object(archive, "cached_pps", side_effect=AssertionError),
              patch.object(pps, "fetch_overpass", return_value="fresh")):
            self.assertEqual(self.fetch(utc="latest"), "fresh")

    def test_budget_shared_between_nrt_and_research(self):
        ref = datetime.now(UTC)-HOUR
        items = [pps.Granule(f"test{i}", "amsr2", ref-HOUR, ref+HOUR, str(i)) for i in range(3)]
        attempts = [[item] for item in items]
        fallback = [pps.parse_granule(GMI.replace("000003", f"{i:06}")) for i in range(8)]
        with (patch.object(pps, "find_granules", return_value=items),
              patch.object(pps, "load_tles", return_value={}),
              patch.object(pps, "candidates", return_value=attempts),
              patch.object(pps, "download", side_effect=TimeoutError) as nrt,
              patch.object(archive, "research_candidates", return_value=fallback),
              patch.object(pps, "pps_open", side_effect=TimeoutError) as research):
            with self.assertRaisesRegex(ValueError, "6 轨"):
                self.fetch(utc=ref.isoformat())
            self.assertEqual((nrt.call_count, research.call_count), (3, 3))

    def test_storm_noaa_empty_research_uses_track_and_explicit_name(self):
        with (patch.object(archive, "list_keys", return_value=[]),
              patch.object(archive, "cmr_names", return_value={GMI}) as cmr,
              patch.object(pps, "pps_open", side_effect=[response(DIRECTORY+GMI), response(orbit_data(0))]),
              patch("mw_center.find_mw_center", return_value=None) as fix):
            stats = self.cli("--storm", "2420", "--utc", REF.isoformat(), "--auto-center",
                             "--storm-name", "自定名", "--lookback-hours", "2",
                             "--out-dir", str(self.cache))
            cmr.assert_called_once_with("gmi", (0., 130.), REF-2*HOUR, REF+2*HOUR, track=TRACK)
            self.assertEqual(fix.call_args.kwargs["files"], [GMI])
            self.assertIn("自定名", stats["output_png"])
            self.assertEqual(stats["source"], "PPS Research")

    def test_fallback_nearest_first_mixed_index_low_band_stops(self):
        other = GMI.replace("GPM.GMI", "F16.SSMIS")
        far = GMI.replace("000003", "000002").replace("S110000-E123000", "S100000-E113000")
        lines = "\n".join(DIRECTORY+n for n in (far, GMI, other))
        with (patch.object(archive, "cmr_names", side_effect=[{other}, TimeoutError()]),
              patch.object(pps, "pps_open", side_effect=[response(lines), response(orbit_data(0)),
                                                       response(orbit_data(1.1)), response(orbit_data(.95))]) as get):
            result = self.fetch(band=37, width_km=500)
            self.assertEqual([c.args[0] for c in get.call_args_list[1:]], [DIRECTORY+n for n in (other, GMI, far)])
            self.assertEqual(result.paths[0].name, far)
            self.assertLess(result.distance_km, 100)

    def test_unindexed_stop_immediately_and_six_attempt_limit(self):
        # Confirmed CMR zero hit on indexed platform skips download completely.
        lines = "\n".join(DIRECTORY+GMI.replace("000003", f"{i:06}") for i in range(10))
        with (patch.object(archive, "cmr_names", return_value=set()),
              patch.object(pps, "pps_open", side_effect=[response(lines)]) as get,
              self.assertRaisesRegex(ValueError, "未找到有效亮温")):
            self.fetch(width_km=300)
        self.assertEqual(get.call_count, 1)

        # CMR network failure falls back and stops at 6 attempts or first hit.
        for count, lat in ((6, 3), (1, 1.1)):
            with (patch.object(archive, "cmr_names", side_effect=OSError("cmr down")),
                  patch.object(pps, "pps_open", side_effect=[response(lines)]+[
                      response(orbit_data(lat)) for _ in range(count)]) as get):
                if count == 6:
                    with self.assertRaisesRegex(ValueError, "6 轨"):
                        self.fetch(width_km=300)
                else:
                    self.assertLess(self.fetch(width_km=300).distance_km, 135)
                self.assertEqual(get.call_count, count+1)
                self.assertFalse(list(self.cache.glob("*.part")))

    def test_failed_download_attempts_count_and_cleanup(self):
        lines = "\n".join(DIRECTORY+GMI.replace("000003", f"{i:06}") for i in range(8))
        with (patch.object(archive, "cmr_names", side_effect=OSError),
              patch.object(pps, "pps_open", side_effect=[response(lines)]+[response("broken") for _ in range(6)]),
              self.assertRaisesRegex(ValueError, "6 轨")):
            self.fetch()
        self.assertFalse(list(self.cache.iterdir()))

    def test_crop_resume_from_partial_file(self):
        payload = crop_data()
        split = len(payload) // 2
        item = archive.parse_crop(crop())
        part = self.cache / (item.name + ".part")
        part.write_bytes(payload[:split])
        tail = response(payload[split:])
        tail.status = 206
        tail.headers = {
            "Content-Range": f"bytes {split}-{len(payload)-1}/{len(payload)}",
            "Content-Length": str(len(payload) - split),
        }
        with patch.object(archive, "urlopen", return_value=tail) as get:
            path = archive.crop_path(item, self.cache)
        req = get.call_args.args[0]
        self.assertEqual(req.get_header("Range"), f"bytes={split}-")
        self.assertEqual(path.read_bytes(), payload)
        self.assertFalse(part.exists())

    def test_unmocked_research_auth_with_fake_netrc(self):
        with (patch.object(pps, "ROOT", self.cache/"app"), patch.dict(pps.os.environ, {}, clear=True),
              patch.object(pps.netrc, "netrc") as net, patch.object(pps, "urlopen") as send):
            net.return_value.hosts = {pps.RESEARCH_HOST: ("research@example.invalid", "", "")}
            self.assertEqual(self.original_email(), "research@example.invalid")
            pps.pps_open("/text"+DIRECTORY, research=True)
            request = send.call_args.args[0]
            self.assertEqual(request.full_url, pps.RESEARCH_BASE + "/text" + DIRECTORY)
            self.assertIn("Authorization", request.unredirected_hdrs)

    def test_menu_four_direct_and_list_aliases(self):
        prompts = {
            None: "未预列出公开过境索引，请填写目标 UTC 以直接检索 NASA PPS 历史归档（例如 2024-10-29T12:30Z）：",
            "NOAA TC PRIMED": "已列出 1 条 TC PRIMED 过境。输入目标 UTC（如 2024-10-29T12:30Z），或直接回车按序号选择：",
            "PPS Research": ("TC PRIMED 暂未收录该气旋，已检索到 1 条 NASA PPS 候选过境"
                             "（AMSR3/MWI 未入公开索引，可直接填 UTC 检索）。"
                             "输入目标 UTC（如 2024-10-29T12:30Z），或直接回车按序号选择："),
        }
        for source, band, width_input, expected, channel, width in (
            (None, "10.85h", [""], "10", "H", "600"),
            ("NOAA TC PRIMED", "36.75", ["800"], "37", "H", "800"),
            ("NOAA TC PRIMED", "37 color", ["1000p"], "37", "COLOR", "1000"),
            ("PPS Research", "", [""], "89", None, "120"),
            ("PPS Research", "89h w", [], "89", "H", "1000"),
            ("NOAA TC PRIMED", "91 V", ["240"], "89", "V", "240"),
            (None, "pct", ["1000p"], "89", "PCT", "1000"),
        ):
            selection = ["1"] if source else []
            row = dict(utc=archive.iso(REF), sensor="gmi", name=CMR_GMI if source == "PPS Research" else crop(),
                       source=source)
            listing = dict(storm="2420-Test", start=archive.iso(REF-2*HOUR), end=archive.iso(REF+3*HOUR),
                           overpasses=[row] if selection else [])
            answers = ["4", "2420", "" if selection else row["utc"], *selection, band, *width_input]
            with (patch("builtins.input", side_effect=answers) as ask, patch.object(sys.stdin, "isatty", return_value=False),
                  patch.object(zhuifeng, "open_preview") as preview, redirect_stdout(StringIO()) as buf,
                  patch.object(subprocess, "run", side_effect=[
                      subprocess.CompletedProcess([], 0, json.dumps(listing)),
                      subprocess.CompletedProcess([], 0, json.dumps({"output_png": "demo.png"}))]) as run):
                self.assertEqual(zhuifeng.main(["--microwave"]), 0)
                cmd = run.call_args.args[0]
                self.assertIn("2420-Test", buf.getvalue())
                self.assertIn("正在查询路径与可用过境…", buf.getvalue())
                self.assertIn(call(prompts[source]), ask.call_args_list)
                if selection:
                    self.assertIn(f"1 {row['utc']} GMI {row['name']}", buf.getvalue())
                    self.assertEqual(cmd[cmd.index("--overpass")+1], row["name"])
                self.assertIn("--auto-center", cmd)
                self.assertEqual(cmd[cmd.index("--width-km")+1], width)
                self.assertEqual("--smooth" in cmd, band == "89h w")
                self.assertEqual("--no-smooth" in cmd, width_input == ["1000p"])
                self.assertEqual("--overpass" in cmd, bool(selection))
                if channel is None:
                    self.assertNotIn("--channel", cmd)
                else:
                    self.assertEqual(cmd[cmd.index("--channel")+1], channel)
                for key, value in (("--band", expected), ("--storm-name", "2420-Test"),
                                   ("--utc", row["utc"]), ("--out-dir", str(ROOT/"出图"))):
                    self.assertEqual(cmd[cmd.index(key)+1], value)
                preview.assert_called_once_with(Path("demo.png"))

        row = dict(utc=archive.iso(REF), sensor="gmi", name=crop(), source="NOAA TC PRIMED")
        listing = dict(storm="2420-Test", start=archive.iso(REF-2*HOUR), end=archive.iso(REF+3*HOUR),
                       overpasses=[row])
        with (patch("builtins.input", side_effect=["4", "2420", "", "1", "10V"]),
              patch.object(sys.stdin, "isatty", return_value=False),
              redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err,
              patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, json.dumps(listing)))):
            self.assertEqual(zhuifeng.main(["--microwave"]), 1)
            self.assertIn("仅支持 H 极化", err.getvalue())

    def test_far_cache_prefers_closer_remote_tc_primed_and_pps(self):
        far_crop = crop(time="160000")
        closer_crop = crop(time="130000", stage="preliminary")
        (self.cache / far_crop).write_bytes(crop_data())
        closer_item = archive.parse_crop(closer_crop)
        with (patch.object(archive, "list_keys", side_effect=lambda p: [closer_item.key] if closer_item.key.startswith(p) else []),
              patch.object(archive, "urlopen", return_value=response(crop_data()))):
            hit = self.fetch(track=TRACK, number=ATCF)
        self.assertEqual(hit.paths, [self.cache / closer_crop])

        # PPS Research also beats a 4 h-old local cache when a closer orbit exists, and skips farther ones.
        old_cache = Path(self.enterContext(TemporaryDirectory()))
        (old_cache / far_crop).write_bytes(crop_data())
        far_pps = GMI.replace("000001", "000001").replace("S110000-E123000", "S060000-E073000")
        near_pps = GMI.replace("000003", "000004").replace("S110000-E123000", "S113000-E124000")
        with (patch.object(archive, "list_keys", return_value=[]),
              patch.object(archive, "cmr_names", return_value={far_pps, near_pps}),
              patch.object(pps, "pps_open", side_effect=[
                  response("\n".join((DIRECTORY+far_pps, DIRECTORY+near_pps))),
                  response(orbit_data(0))]) as get):
            hit = archive.fetch_overpass((0, 130), utc=REF.isoformat(), cache=old_cache,
                                         track=TRACK, number=ATCF)
        self.assertEqual(hit.paths, [old_cache / near_pps])
        self.assertEqual([c.args[0] for c in get.call_args_list[1:]], [DIRECTORY + near_pps])

    def test_dynamic_track_center_cmr_bbox_and_overpass_center_sync(self):
        # Fast-moving storm: +2 deg lat in 5 h (> 220 km), plus antimeridian bbox split.
        fast = hsd.make_track("jma", "2421", "Fast", [
            hsd.track_point(REF-5*HOUR, 0.0, 130.0),
            hsd.track_point(REF+5*HOUR, 4.0, 130.0),
        ])
        dateline = hsd.make_track("local", "dl", "", [
            hsd.track_point(REF-2*HOUR, 20.0, 179.0),
            hsd.track_point(REF+2*HOUR, 20.0, -179.0),
        ])
        boxes = archive.track_bboxes(dateline, REF-2*HOUR, REF+2*HOUR)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0][2], 180.0)
        self.assertEqual(boxes[1][0], -180.0)

        # Orbit scans at REF+5h near lat=4.0 (444 km away from REF's lat=2.0).
        buf = BytesIO()
        when = REF + 5*HOUR
        with h5py.File(buf, "w") as file:
            group = file.create_group("S1")
            group["Latitude"], group["Longitude"] = np.mgrid[3.9:4.11:.05, 129.9:130.11:.05]
            group["Tc"] = np.full((5, 5, 9), 240.)
            clock = group.create_group("ScanTime")
            for key in ("Year", "Month", "DayOfMonth", "Hour", "Minute", "Second", "MilliSecond"):
                value = when.day if key == "DayOfMonth" else getattr(when, key.lower(), 0)
                clock[key] = np.full(5, value)
        fast_gmi = GMI.replace("S110000-E123000", "S163000-E173000")
        with (patch.object(hsd, "online_track", return_value=fast),
              patch.object(archive, "list_keys", return_value=[]),
              patch.object(archive, "urlopen", return_value=response(json.dumps(
                  {"feed": {"entry": [{"producer_granule_id": fast_gmi}]}}))) as cmr,
              patch.object(pps, "pps_open", side_effect=[response(DIRECTORY+fast_gmi), response(buf.getvalue())])):
            stats = self.cli("--storm", "2421", "--utc", REF.isoformat(), "--out-dir", str(self.cache))
        query = parse_qs(urlsplit(cmr.call_args.args[0]).query)
        self.assertIn("bounding_box", query)
        self.assertNotIn("point", query)
        self.assertEqual(stats["source"], "PPS Research")
        self.assertAlmostEqual(stats["center_latlon"][0], 4.0, places=2)

    def test_cmr_cross_version_match_and_unindexed_platforms(self):
        v7_cmr = GMI.replace("V08A.nc", "V07A.HDF5")
        amsr3 = "1C.GOSATGW.AMSR3.XCAL2016-V.20241029-S110000-E123000.000010.V08A.nc"
        mwi = "1C.WSFM1.MWI.XCAL2016-V.20241029-S110000-E123000.000011.V08A.nc"
        lines = "\n".join(DIRECTORY + n for n in (GMI, amsr3, mwi))
        with (patch.object(pps, "pps_open", return_value=response(lines)),
              patch.object(archive, "cmr_names", return_value={v7_cmr}) as cmr):
            items = archive.research_candidates((0, 130), "auto", 89, REF, REF-HOUR, REF+HOUR)
        # Only indexed platform (gmi) queries CMR; amsr3 and mwi go straight to fallback.
        cmr.assert_called_once()
        self.assertEqual([f.name for f in items], [GMI, amsr3, mwi])
