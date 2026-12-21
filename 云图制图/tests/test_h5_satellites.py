"""仅用工作区临时 HDF5、内存 S3 响应和本地路径，不访问网络。"""
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from io import StringIO
import json
import math
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import h5py
import numpy as np
from PIL import Image

from 云图制图 import cloud_h5 as h5, cloud_hd as hd, cloud_specs as specs
from 云图制图.tests.test_inputs import DAY, OfflineTest, Response, ci

GK = (0, 128.2)
KOREA = (37.2, 126.7)
KONG_REY = (20.7, 123.2)
FY = (0, 104.7)


def ami(root, channel="IR105", mode="LA", utc=DAY, size=128, center=None):
    path = root / h5.filename(utc, channel, mode)
    with h5py.File(path, "w") as f:
        vis = channel == "VI006"
        fac = 20425338.9 * (4 if vis else 1)
        coff = loff = size/2 + 1
        if center is not None:
            probe = dict(sub_lon=128.2, rs=42164., req=6378.137, rpol=6356.7523,
                         CFAC=fac, LFAC=fac, COFF=0., LOFF=0.)
            dy, dx = ci.hsd.project(*center, probe)
            loff, coff = float(size/2 + 1 - dy), float(size/2 + 1 - dx)
        f.attrs.update(sub_longitude=[math.radians(128.2)], nominal_satellite_height=[42164000.],
                       earth_equatorial_radius=[6378137.], earth_polar_radius=[6356752.3],
                       cfac=[fac], lfac=[-fac], coff=[coff], loff=[loff],
                       DN_to_Radiance_Gain=[.1 if vis else -.02],
                       DN_to_Radiance_Offset=[-1. if vis else 160.], file_name=path.name)
        if vis:
            f.attrs["Radiance_to_Albedo_c"] = [.01]
        else:
            f.attrs.update(Teff_to_Tbb_c0=[-.2], Teff_to_Tbb_c1=[1.001], Teff_to_Tbb_c2=[-1e-6],
                           Plank_constant_h=[6.62607015e-34], Boltzmann_constant_k=[1.380649e-23],
                           light_speed=[299792458.], channel_center_wavelength=[10.5])
        ds = f.create_dataset("image_pixel_values", shape=(size, size), dtype="u2",
                              fillvalue=510 if vis else 4000)
        ds.attrs.update(number_of_valid_bits_per_pixel=[12 if vis else 13], channel_name=channel)
    return path


def agri(root, sat="FY4A", mode="DISK", meters=4000, channels=None, utc=DAY, size=128):
    stamp = utc.strftime("%Y%m%d%H%M%S")
    path = root / f"{sat}-_AGRI--_N_{mode}_1047E_L1-_FDI-_MULT_NOM_{stamp}_{stamp}_{meters:04d}M_V0001.HDF"
    count = 14 if sat == "FY4A" else 15
    if channels is None:
        channels = [2] if meters == 500 else range(1, count+1)
    with h5py.File(path, "w") as f:
        off = int(h5.FY_GRID[meters][0])
        f.attrs.update({"NOMCenterLon": [FY[1]], "Begin Line Number": [off-size//2],
                        "Begin Pixel Number": [off-size//2+3], "NOMSatHeight": [35785863.],
                        "Satellite Name": sat, "Observing Beginning Date": str(utc.date()),
                        "Observing Beginning Time": utc.strftime("%H:%M:%S.000"),
                        "Data Level": "L1", "Resolution": [meters], "Observation Mode": mode})
        data, cal = (f, f) if sat == "FY4A" else (f.create_group("Data"), f.create_group("Calibration"))
        coef = np.zeros((1 if meters == 500 else count, 2), dtype="f4")
        coef[0 if meters == 500 else 1] = [.01 if meters == 500 else .02, -.05]
        cal.create_dataset("CALIBRATION_COEF(SCALE+OFFSET)", data=coef)
        for c in channels:
            ds = data.create_dataset(f"NOMChannel{c:02d}", shape=(size, size), dtype="u2", fillvalue=20)
            ds.attrs.update(FillValue=[31], _FillValue=[30], valid_range=[0, 60])
            lut = np.arange(50, dtype="f4") + 200 + c
            lut[0:3] = [0, np.nan, np.inf]
            cal.create_dataset(f"CALChannel{c:02d}", data=lut)
    return path


class H5Tests(OfflineTest):
    def call(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = hd.main([*map(str, args), "--json", "--no-preview", "--no-coast",
                            "--out-dir", str(self.root / "out")])
        self.assertEqual(code, 0, (out.getvalue(), err.getvalue()))
        return json.loads(out.getvalue())

    def test_ami_geometry_and_temperature(self):
        for mode in ("LA", "FD"):
            path = ami(self.root, mode=mode)
            m = h5.validate_gk(path)
            self.assertAlmostEqual(m["sub_lon"], 128.2)
            self.assertEqual((m["rs"], m["req"], m["rpol"]), (42164., 6378.137, 6356.7523))
            self.assertEqual(m["LFAC"], 20425338.9)
            self.assertLess(ci.hsd.project(1, 128.2, m)[0], 65)
            self.assertTrue(ci.target_covers(m, GK, 100))
            self.assertFalse(ci.target_covers(m, GK, 300))
            with h5py.File(path, "r+") as f:
                f["image_pixel_values"][64, 64] = 5000
            scene, = ci.local_scenes(path)
            data, tag = h5.sample_band(scene, "IR105", [0], [128.2])
            self.assertEqual((tag, data.dtype), ("IR105", np.float32))
            h, k, c, v = 6.62607015e-34, 1.380649e-23, 299792458, 1/10.35e-6
            t = h*c*v / (k*math.log1p(2*h*c*c*v**3 / (60*1e-5)))
            self.assertAlmostEqual(float(data[0]), -.2+1.001*t-1e-6*t*t-273.15, places=3)

    def test_ami_dqf_valid_bits_albedo_and_edges(self):
        path = ami(self.root, "VI006")
        with h5py.File(path, "r+") as f:
            ds = f["image_pixel_values"]
            ds.attrs.update(number_of_total_bits_per_pixel=[16], number_of_data_quality_flag_bits_per_pixel=[2])
            ds[10, 0:5] = [510+4096, 610+16384, 710+32768, 810+49152, 9]
        scene, = ci.local_scenes(path.rename(self.root/"renamed.NC"))
        coords = (np.full(7, 11.), np.array([1-1e-11, 2, 3, 4, 5, 2.5, 1.25]))
        with patch.object(ci.hsd, "project", return_value=coords):
            data, _ = h5.sample_band(scene, "VI006", *coords)
        np.testing.assert_allclose(data, [.5, .6, np.nan, np.nan, np.nan, .6, .525], atol=1e-6)

    def test_ami_png_labels_and_mode(self):
        files = [ami(self.root, c, m) for m in ("FD", "LA") for c in ("IR105", "VI006")]
        with patch.object(hd, "_label", wraps=hd._label) as labels:
            frame = self.call(*files, "--center", *GK, "--specs", "BD:100", "EVIS:100")
        self.assertEqual(frame["mode"], "LA")
        lines = [call.args[3] for call in labels.call_args_list]
        self.assertIn("GK-2A IR105 BD (LA, 100km)", lines)
        self.assertIn("GK-2A VI006 EVIS (LA, 100km)", lines)
        self.assertTrue(any("Res = 0.5km" in s for s in lines))
        self.assertIn("_GK2A_", frame["output_pngs"][0])
        self.assertEqual(self.call("--center", *GK, "--specs", "BD:300", *files)["mode"], "FD")

    def test_sat_cli_online_mocked(self):
        ir = ami(self.root, mode="FD")
        with patch.object(h5, "list_hour", return_value={ir.name}), patch.object(ci, "fetch_scene") as ahi:
            for sat in ("gk2a", "auto"):
                frame = self.call("--center", *GK, "--specs", "BD:100", "--sat", sat, "--no-target",
                                  "--cache", self.root, "--utc", DAY.isoformat())
                self.assertEqual((frame["satellite"], frame["mode"]), ("GK2A", "FD"))
                self.assertEqual(frame["outputs"][0]["resolution_km"], {"IR105": 2.})
            ahi.assert_not_called()

    def test_agri_thermal_validity_regc_offsets(self):
        path = agri(self.root, "FY4B", "REGC")
        with h5py.File(path, "r+") as f:
            ds = f["Data/NOMChannel13"]
            ds[64:66, 61:63] = [[10, 12], [14, 16]]
            ds[5, 0:10] = [30, 31, 50, 65534, 65535, 0, 1, 2, 20, 29]
            ds.attrs["valid_range"] = [0, 28]
        scene, = ci.local_scenes(path)
        self.assertEqual(scene.mode, "REGC")
        data, _ = h5.sample_band(scene, "C13", [0], [104.7])
        self.assertAlmostEqual(float(data[0]), 226-273.15, places=4)
        coords = (np.full(10, 1373-64+5), np.arange(10)+1373-64+3)
        with patch.object(ci.hsd, "project", return_value=coords):
            data, _ = h5.sample_band(scene, "C13", *coords)
        np.testing.assert_allclose(data, [np.nan]*8+[233-273.15, np.nan], atol=1e-5)

    def test_agri_height_units_and_axes(self):
        for height in (42164000, 35785863, 42164, 35785.863):
            m = h5.fy_projection(dict(NOMCenterLon=105., NOMSatHeight=height, dEA=6378137,
                                      dObRecFlat=298.257223563), 2000)
            self.assertAlmostEqual(m["rs"], 42164)
            self.assertAlmostEqual(m["rpol"], 6356.7523, places=4)
            self.assertEqual((m["COFF"], m["LFAC"]), (2747.5, 20466274.))

    def test_agri_reflectance_merge_and_labels(self):
        low = agri(self.root, "FY4B")
        high = agri(self.root, "FY4B", "REGC", 500, size=256)
        for files, km, albedo, mode in (([low], 4., .35, "DISK"), ([high, low], .5, .15, "REGC")):
            scene, = ci.local_scenes(files)
            self.assertEqual(scene.resolution_km["C02"], km)
            self.assertEqual(scene.files["C02"], files)
            self.assertEqual(scene.files["C13"], [low])
            self.assertEqual(scene.band_modes["C02"], mode)
            data, _ = h5.sample_band(scene, "C02", [0], [104.7])
            self.assertAlmostEqual(float(data[0]), albedo, places=5)
            with patch.object(hd, "_label", wraps=hd._label) as labels:
                frame = self.call("--center", *FY, "--specs", "VIS:100", "OTT:100", *files)
            lines = [call.args[3] for call in labels.call_args_list]
            self.assertIn(f"FY-4B C02 VIS ({mode}, 100km)", lines)
            self.assertIn("FY-4B C13 OTT (DISK, 100km)", lines)
            self.assertTrue(any(f"Res = {km:.1f}km" in s for s in lines))
            for path in frame["output_pngs"]:
                self.assertIn("_FY4B_", path)
                with Image.open(path) as im:
                    self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
        with h5py.File(high, "r+") as f:
            f["Data/NOMChannel02"][128:130, 125:127] = [[1, 31], [65534, 61]]
        self.assertTrue(np.isnan(h5.sample_band(scene, "C02", [0], [104.7])[0]).all())

    def test_agri_regc_disk_fallback_straddle_and_no_target(self):
        low = agri(self.root, "FY4B")
        high = agri(self.root, "FY4B", "REGC", 500, size=256)
        # ① 图心完全位于 REGC 外、DISK 内：自动回退 DISK (Res = 4.0km)
        with patch.object(hd, "_label", wraps=hd._label) as labels:
            frame = self.call("--center", 1.5, FY[1], "--specs", "VIS:100", high, low)
        lines = [call.args[3] for call in labels.call_args_list]
        self.assertEqual(frame["mode"], "DISK")
        self.assertEqual(frame["outputs"][0]["mode"], "DISK")
        self.assertEqual(frame["outputs"][0]["resolution_km"], {"C02": 4.})
        self.assertIn("FY-4B C02 VIS (DISK, 100km)", lines)
        self.assertTrue(any("Res = 4.0km" in s for s in lines))
        # ② 跨界拼接：同时命中 REGC 与 DISK
        with patch.object(hd, "_label", wraps=hd._label) as labels:
            frame = self.call("--center", 0.6, FY[1], "--specs", "VIS:100", high, low)
        lines = [call.args[3] for call in labels.call_args_list]
        self.assertEqual(frame["outputs"][0]["mode"], "REGC/DISK")
        self.assertEqual(frame["outputs"][0]["resolution_km"], {"C02": .5})
        self.assertIn("FY-4B C02 VIS (REGC/DISK, 100km)", lines)
        self.assertTrue(any("Res = 0.5km" in s for s in lines))
        # ③ 同帧并存且开启 --no-target：仅保留并使用 DISK
        with patch.object(hd, "_label", wraps=hd._label) as labels:
            frame = self.call("--center", *FY, "--specs", "VIS:100", "--no-target", high, low)
        lines = [call.args[3] for call in labels.call_args_list]
        self.assertEqual(frame["mode"], "DISK")
        self.assertEqual(frame["outputs"][0]["mode"], "DISK")
        self.assertEqual(frame["outputs"][0]["resolution_km"], {"C02": 4.})
        self.assertIn("FY-4B C02 VIS (DISK, 100km)", lines)
        self.assertTrue(any("Res = 4.0km" in s for s in lines))
        # ④ 仅有 REGC 且开启 --no-target：清晰报错
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = hd.main([str(high), "--center", *map(str, FY), "--specs", "VIS:100", "--no-target",
                            "--json", "--no-preview", "--no-coast", "--out-dir", str(self.root / "out")])
        self.assertEqual(code, 1)
        self.assertIn("error", json.loads(out.getvalue()))

    def test_cross_satellite_awv_and_ir(self):
        a, b = agri(self.root), agri(self.root, "FY4B")
        with patch.object(hd, "_label", wraps=hd._label) as labels:
            output = self.call(a, b, "--center", *FY, "--specs", "AWV:100", "BD:100")
        lines = [call.args[3] for call in labels.call_args_list]
        for index, (sat, last, band, mean) in enumerate((("A", 10, 12, 9.5), ("B", 11, 13, 10))):
            awv, bd = output["frames"][index]["outputs"]
            self.assertIn(f"FY-4{sat} C09-{last} AWV (DISK, 100km)", lines)
            self.assertIn(f"FY-4{sat} C{band} BD (DISK, 100km)", lines)
            self.assertIn(f"_FY4{sat}_", bd["path"])
            self.assertAlmostEqual(awv["stats"]["Tmin"], 220+mean-273.15, delta=.06)
            self.assertAlmostEqual(bd["stats"]["Tmin"], 220+band-273.15, delta=.06)

    def test_pvis_fallback_and_partial_fill(self):
        night = DAY + timedelta(hours=12)
        a = agri(self.root, channels=(7, 12, 13), utc=night)
        b = agri(self.root, "FY4B", "REGC", utc=night)
        with h5py.File(b, "r+") as f:
            f["Data/NOMChannel08"][64, 61] = 65535
        scene, = ci.local_scenes(b)
        data, tag = h5.sample_band(scene, "C08", [0], [104.7])
        self.assertEqual(tag, "C08")
        self.assertAlmostEqual(float(data[0]), 227.75-273.15, places=4)
        with patch.object(hd, "_label", wraps=hd._label) as labels:
            self.call(a, b, "--center", *FY, "--specs", "PVIS:100")
        lines = [call.args[3] for call in labels.call_args_list]
        self.assertIn("FY-4A C07/12/13 PVIS (DISK, 100km)", lines)
        self.assertIn("FY-4B C08/13/14 PVIS (REGC, 100km)", lines)
        with h5py.File(b, "r+") as f:
            f["Data/NOMChannel08"][50:80, 48:78] = 65535
        self.assertEqual(h5.sample_band(scene, "C08", [0], [104.7])[1], "C07")

    def test_agri_metadata_fallback_and_seconds(self):
        first = agri(self.root).rename(self.root/"renamed.hdf")
        second = agri(self.root, utc=DAY+timedelta(seconds=1))
        scenes = ci.local_scenes([second, first])
        self.assertEqual([s.utc for s in scenes], [DAY, DAY+timedelta(seconds=1)])
        self.assertEqual(scenes[0].satellite, "FY4A")

    def test_only_window_reads(self):
        original = h5py.Dataset.__getitem__
        reads = []

        def guard(ds, key):
            if ds.name.endswith("image_pixel_values") or "NOMChannel" in ds.name:
                self.assertIsInstance(key, tuple)
                self.assertEqual(len(key), 2)
                for part, size in zip(key, ds.shape):
                    self.assertIsInstance(part, slice)
                    self.assertIsNotNone(part.start)
                    self.assertIsNotNone(part.stop)
                    self.assertLess(part.stop-part.start, size)
                    self.assertLessEqual(part.stop-part.start, 7)
                reads.append(ds.name)
            return original(ds, key)

        files = [ami(self.root, mode="FD", size=22000), agri(self.root, "FY4B", size=2748)]
        with patch.object(h5py.Dataset, "__getitem__", guard):
            for file, channel, center in zip(files, ["IR105", "C13"], [GK, FY]):
                scene, = ci.local_scenes(file)
                h5.sample_band(scene, channel, [0], [center[1]])
                h5.sample_band(scene, channel, [0], [-30])
        self.assertEqual(reads, ["/image_pixel_values", "/Data/NOMChannel13"])

    def test_ami_full_extent_is_tiled_without_seam(self):
        path = ami(self.root, "VI006", size=16)
        with h5py.File(path, "r+") as f:
            f["image_pixel_values"][8, 8] = 710
        scene, = ci.local_scenes(path)
        coords = (np.array([1., 8.5, 16.]), np.array([1., 9., 16.]))
        with patch.object(ci.hsd, "project", return_value=coords), \
             patch.object(h5, "_gk_calibrate", wraps=h5._gk_calibrate) as calibrate:
            data, _ = h5.sample_band(scene, "VI006", *coords)
        np.testing.assert_allclose(data, [.5, .6, .5], atol=1e-6)
        self.assertEqual([c.args[0].shape for c in calibrate.call_args_list], [(8, 16), (8, 16)])

    def test_active_storms_match_selected_disk(self):
        rows = [dict(center=[0, lon]) for lon in (52, 128, 215, 30)]
        data = dict(storms=rows, status="全球共 4 条活跃系统定位，来源读取失败")
        for sat, expected in (("gk2a", rows[:2]), ("auto", rows[:3])):
            with patch.object(ci.hsd, "active_storms", return_value=data) as active:
                result = self.call("--sat", sat, "--list-storms")
            active.assert_called_once_with(disk_only=False)
            self.assertEqual(result["storms"], expected)
            self.assertIn("来源读取失败", result["status"])
            self.assertIn(f"可视范围内 {len(expected)} 条", result["status"])

    def test_inspect_track_satellite_and_local_disk(self):
        track = {"points": [dict(utc=DAY.isoformat(), lat=0, lon=52)]}
        self.assertIsNone(hd.inspect_track(track)["disk_start_utc"])
        self.assertTrue(hd.inspect_track(track, "gk2a")["disk_start_utc"])
        self.assertTrue(hd.inspect_track(track, "auto")["disk_start_utc"])
        track["points"][0]["lon"] = 30
        path = agri(self.root)
        self.assertIsNone(hd.inspect_track(track, "auto")["example_utc"])
        self.assertTrue(hd.inspect_track(track, scenes=ci.local_scenes(path))["example_utc"])
        self.assertTrue(hd._resolve((0, 30), None, specs.parse_specs("BD"), DAY,
                                    scene=ci.local_scenes(path)[0]))


class ArchiveTests(OfflineTest):
    def plan(self, t):
        return KOREA, {3, 13}, {3: 100, 13: 100}

    def test_hour_pagination(self):
        first = (b"<ListBucketResult xmlns='urn:s3'><Contents><Key>prefix/a.nc</Key></Contents>"
                 b"<IsTruncated>true</IsTruncated><NextContinuationToken>a+/=</NextContinuationToken>"
                 b"</ListBucketResult>")
        last = (b"<ListBucketResult><Contents><Key>prefix/b.nc</Key></Contents>"
                b"<IsTruncated>false</IsTruncated></ListBucketResult>")
        self.net.side_effect = [Response(first), Response(last)]
        self.assertEqual(h5.list_hour(DAY, "LA"), {"a.nc", "b.nc"})
        query = parse_qs(urlsplit(self.net.call_args.args[0]).query)
        self.assertEqual(query, {"list-type": ["2"], "prefix": [h5._prefix(DAY, "LA")],
                                 "continuation-token": ["a+/="]})
        self.net.side_effect = [Response(first), Response(first)]
        with self.assertRaisesRegex(OSError, "分页"):
            h5.list_hour(DAY, "LA")

    def test_cache_la_probe_coverage_and_fd(self):
        t = DAY + timedelta(seconds=90)
        ami(self.root, "VI006", center=KOREA)
        self.assertFalse(h5.is_slot_cached(t, {3}, self.root, center=KOREA, width=100))
        ami(self.root, center=KOREA)
        for sat in ("gk2a", "auto"):
            self.assertTrue(h5.is_slot_cached(t, {3}, self.root, center=KOREA, width=100, sat=sat))
            self.assertFalse(h5.is_slot_cached(t, {3, 13}, self.root, center=KOREA, width={3: 100, 13: 300}, sat=sat))
            self.assertFalse(h5.is_slot_cached(t, {3}, self.root, center=KOREA, target=False, sat=sat))
        ami(self.root, "IR105", "FD")
        self.assertTrue(h5.is_slot_cached(t, {13}, self.root, center=KOREA, width=300))
        self.assertFalse(h5.is_slot_cached(t, {3, 13}, self.root, center=KOREA, width=300))
        self.assertFalse(h5.is_slot_cached(DAY+timedelta(minutes=8), {13}, self.root, center=KOREA))
        self.net.assert_not_called()

    def test_low_latitude_skips_la_listing(self):
        ami(self.root, "IR105", "LA")
        self.assertFalse(h5.la_might_cover(KONG_REY, 100))
        self.assertTrue(h5.la_might_cover(KOREA, 500))
        for sat in ("gk2a", "auto"):
            with patch.object(h5, "validate_gk") as validate:
                self.assertFalse(h5.is_slot_cached(DAY, {13}, self.root, sat=sat, center=KONG_REY, width=100))
                validate.assert_not_called()
        fd = ami(self.root, "IR105", "FD")
        plan = lambda t: (KONG_REY, {13}, {13: 100})
        for sat in ("gk2a", "auto"):
            with patch.object(h5, "list_hour", return_value={fd.name}) as query:
                scene = h5.fetch_scene(DAY, plan, self.root, sat=sat, target=True)
            self.assertEqual((scene.satellite, scene.mode), ("GK2A", "FD"))
            self.assertNotIn("LA", [c.args[1] for c in query.call_args_list])
            with patch.object(h5, "validate_gk") as validate:
                self.assertTrue(h5.is_slot_cached(DAY, {13}, self.root, sat=sat, center=KONG_REY, width=100))
                validate.assert_not_called()

    def test_auto_cache_prefers_same_satellite_as_download(self):
        ami(self.root, "IR105", "FD")
        ami(self.root, "VI006", "FD")
        def cached(lon, band):
            return h5.is_slot_cached(DAY, {band}, self.root, center=(0, lon), target=False, sat="auto")

        self.assertTrue(cached(52, 3))
        self.assertTrue(cached(134.449, 13))
        self.assertFalse(cached(134.45, 13))
        self.assertFalse(cached(128, 3))
        self.write(ci.filename(DAY, 3, "FLDK"))
        self.assertTrue(cached(128, 3))
        self.net.assert_not_called()

    def test_la_listing_probe_range_and_latest(self):
        ir = ami(self.root, center=KOREA)
        vis = ami(self.root, "VI006", center=KOREA)
        listing = "<ListBucketResult xmlns='urn:s3'>" + "".join(
            f"<Contents><Key>prefix/{p.name}</Key></Contents>" for p in (vis, ir)) + "</ListBucketResult>"
        cache = self.root / "cache"
        cache.mkdir()
        body = ir.read_bytes()
        part = cache/(ir.name+".part")
        part.write_bytes(body[:100])
        self.net.side_effect = [Response(listing.encode()),
                                Response(body[100:], 206, f"bytes 100-{len(body)-1}/{len(body)}"),
                                Response(vis.read_bytes())]
        scene = h5.fetch_scene(DAY+timedelta(minutes=5), self.plan, cache, latest=True)
        self.assertEqual((scene.utc, scene.mode, scene.satellite), (DAY, "LA", "GK2A"))
        self.assertFalse(part.exists())
        listing_call, first, second = self.net.call_args_list
        self.assertIn("list-type=2&prefix=AMI/L1B/LA/202610/29/03/", listing_call.args[0])
        self.assertEqual(first.args[0].get_header("Range"), "bytes=100-")
        self.assertEqual(first.args[0].full_url, h5.BASE+"AMI/L1B/LA/202610/29/03/"+ir.name)
        self.assertTrue(second.args[0].full_url.endswith(vis.name))

    def test_la_window_overflow_probes_only_ir_then_nearest_fd(self):
        t = DAY+timedelta(minutes=8)
        ir, vis = ami(self.root, utc=t, center=KOREA), ami(self.root, "VI006", utc=t, center=KOREA)
        fd = ami(self.root, "VI006", mode="FD", utc=DAY+timedelta(minutes=10))
        plan = lambda utc: (KOREA, {3}, {3: 800})
        with patch.object(h5, "list_hour", side_effect=[{ir.name, vis.name}, {fd.name}]), \
             patch.object(ci, "download", wraps=ci.download) as download:
            scene = h5.fetch_scene(t+timedelta(seconds=15), plan, self.root)
        self.assertEqual([call.args[1] for call in download.call_args_list], [ir, fd])
        self.assertEqual(scene.mode, "FD")
        self.assertEqual(scene.utc, DAY+timedelta(minutes=10))

    def test_missing_la_band_and_no_target(self):
        ir = ami(self.root, center=KOREA)
        full = {ami(self.root, c, mode="FD").name for c in ("IR105", "VI006")}
        for target in (True, False):
            with patch.object(h5, "list_hour", side_effect=[{ir.name}, full] if target else [full]) as query:
                scene = h5.fetch_scene(DAY, self.plan, self.root, target=target)
                self.assertEqual(scene.mode, "FD")
                self.assertEqual(query.call_args_list[0].args[1], "LA" if target else "FD")

    def test_latest_uncovered_uses_one_probe(self):
        old = ami(self.root, center=KOREA)
        t = DAY+timedelta(minutes=2)
        new = ami(self.root, utc=t, center=KOREA)
        fd = ami(self.root, mode="FD")
        with patch.object(h5, "list_hour", side_effect=[{new.name, old.name}, {fd.name}]), \
             patch.object(ci, "download", wraps=ci.download) as download:
            scene = h5.fetch_scene(t, lambda when: (KOREA, {13}, 800), self.root, latest=True)
        self.assertEqual(scene.mode, "FD")
        self.assertEqual([c.args[1] for c in download.call_args_list], [new, fd])

    def test_auto_does_not_treat_io_failure_as_missing_scan(self):
        with patch.object(ci, "fetch_scene", side_effect=OSError("校验失败")), \
             patch.object(h5, "_find_gk") as gk:
            with self.assertRaisesRegex(OSError, "校验失败"):
                h5.fetch_scene(DAY, self.plan, self.root, sat="auto", target=False)
            gk.assert_not_called()

    def test_bad_part_is_deleted(self):
        path = ami(self.root)
        dest = self.root/"cache"/path.name
        for key in ("lfac", "Teff_to_Tbb_c1", "image_pixel_values"):
            with h5py.File(ami(self.root), "r+") as f:
                if key in f.attrs:
                    del f.attrs[key]
                else:
                    del f[key]
                    f.create_dataset(key, shape=(2,), dtype="u2")
            self.net.side_effect = [Response(path.read_bytes())]
            with self.assertRaisesRegex(OSError, "校验失败"):
                ci.download(self.url, dest, validator=h5.validate_gk)
            self.assertFalse(dest.exists())
            self.assertFalse(Path(str(dest)+".part").exists())

    def test_large_resume_warning(self):
        total = 480*1024**2
        with self.part.open("wb") as f:
            f.truncate(total-1)
        self.net.side_effect = [Response(b"x", 206, f"bytes {total-1}-{total-1}/{total}")]
        err = StringIO()
        with redirect_stderr(err):
            ci.download(self.url, self.dest, validator=lambda p: p.stat().st_size == total)
        self.assertIn("480.0 MB", err.getvalue())
        self.assertIn(self.dest.name, err.getvalue())

    def test_auto_routing(self):
        cases = [
            # 请求时刻、经度、配方、目标域开关、LA 可用性、缺帧来源、预期调用顺序
            (h5.START-timedelta(seconds=1), 128, {13}, True, True, None, ["AHI"]),
            (DAY, 215, {13}, True, True, None, ["AHI"]),
            (DAY, 52, {3}, True, False, None, ["LA", "FD"]),
            (DAY, 150, {3}, True, True, None, ["LA"]),
            (DAY, 134.449, {13}, True, False, None, ["LA", "FD"]),
            (DAY, 134.45, {13}, True, False, None, ["LA", "AHI"]),
            (DAY, 128, {13}, False, True, "FD", ["FD", "AHI"]),
            (DAY, 128, {13, 3}, False, True, None, ["AHI"]),
            (DAY, 128, {3}, True, False, "AHI", ["LA", "AHI", "FD"]),
            (DAY, -165, {13}, False, False, None, ["AHI"]),
        ]
        for utc, lon, bands, target, covered, missing, expected in cases:
            calls = []

            def ahi(*args, **kwargs):
                calls.append("AHI")
                if missing == "AHI":
                    raise ci.MissingScan("缺帧")
                return ci.Scene(utc, "FLDK", "H09")

            def gk(t, plan, cache, mode, latest):
                calls.append(mode)
                if mode == missing or (mode == "LA" and not covered):
                    return None
                return ci.Scene(t, mode, "GK2A")

            with self.subTest(lon=lon, bands=bands, target=target, missing=missing), \
                 patch.object(ci, "fetch_scene", side_effect=ahi), patch.object(h5, "_find_gk", side_effect=gk):
                scene = h5.fetch_scene(utc, lambda t: ((0, lon), bands, 100), self.root,
                                       sat="auto", target=target)
                self.assertEqual(calls, expected)
                self.assertEqual(scene.satellite, "H09" if expected[-1] == "AHI" else "GK2A")

    def test_gk_no_himawari_fallback(self):
        with patch.object(h5, "list_hour", return_value=set()), patch.object(ci, "fetch_scene") as ahi:
            with self.assertRaisesRegex(OSError, "GK-2A"):
                h5.fetch_scene(DAY, self.plan, self.root)
            with self.assertRaisesRegex(ValueError, "2023"):
                h5.fetch_scene(h5.START-timedelta(seconds=1), self.plan, self.root)
            ahi.assert_not_called()

    def test_all_gk_product_channels(self):
        for kind, expected in (("AWV", ["wv063", "wv069", "wv073"]),
                               ("PVISB", ["sw038", "ir105", "ir123"]),
                               ("OTT", ["ir105"]), ("VIS", ["vi006"])):
            bands = specs.BANDS[kind]
            files = [ami(self.root, c.upper(), "FD") for c in expected]
            with patch.object(h5, "list_hour", return_value={p.name for p in files}):
                scene = h5.fetch_scene(DAY, lambda t: (GK, bands, 100), self.root, target=False)
            self.assertEqual(set(scene.files), {c.upper() for c in expected})
            for channel in scene.files:
                self.assertTrue(np.isfinite(h5.sample_band(scene, channel, *GK)[0]))
