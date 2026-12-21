from contextlib import redirect_stdout, redirect_stderr
from datetime import timedelta
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from 云图制图 import cloud_hd as hd, cloud_recipes as r, cloud_specs as specs
from 云图制图.tests.test_inputs import CENTER, DAY, OfflineTest, ci


class RecipesTests(unittest.TestCase):
    def test_bd_cuts_and_stats(self):
        t = np.array([[-90, -80.5, -75.5, -69.5, -63.5, -53.5, -41.5,
                       -30.5, -10.75, 9, 30, np.nan]], "f4")
        product = r.render_recipe("BD", {13:t}, dx_km=50)
        np.testing.assert_array_equal(product.rgb[0,:,0], [85,135,255,0,160,110,60,202,156,242,48,32])
        self.assertEqual(product.stats, {"Tmin":-90, "Teye":-41.5})
        self.assertEqual(product.legend["levels"], r.LEVELS)

    def test_all_products(self):
        lat, lon, dx = hd.make_grid((23.5,121), 400, 96)
        t = np.linspace(-95,30,lat.size,dtype="f4").reshape(lat.shape)
        b = {3:(t+95)/100, 7:t-1, 8:t-2, 9:t-4, 10:t, 13:t, 15:t-1}
        for kind in specs.BANDS:
            with self.subTest(kind=kind):
                p = r.render_recipe(kind, b, dx_km=dx, lat=lat, lon=lon, zenith=np.full_like(t,30))
                self.assertEqual(p.rgb.dtype, np.uint8)
                self.assertEqual(p.rgb.shape, (96,96,3))
                self.assertGreater(np.ptp(p.rgb), 80)
                if kind in ("OTT","AWV"):
                    self.assertEqual(p.legend["lut"].shape[1], 3)
                    self.assertGreater(p.legend["warm"], p.legend["cold"])
                if kind in ("VIS","EVIS","PVIS","BD"):
                    np.testing.assert_array_equal(p.rgb[:,:,0], p.rgb[:,:,2])

    def test_awv_mean_and_extremes(self):
        b = {8:[[-10,-20,np.nan]], 9:[[-20,np.nan,np.nan]], 10:[[-30,-24,np.nan]]}
        p = r.render_recipe("AWV", b, dx_km=160)
        self.assertEqual(p.stats, {"Tmin":-22, "WVmax":-22})
        self.assertEqual(tuple(p.rgb[0,2]), (26,32,41))

    def test_texture_noon_and_terminator(self):
        x = np.linspace(0, 16*np.pi, 64, dtype="f4")
        reflectance = .95 + .025*np.sin(x)[None,:]*np.ones((48,1), "f4")
        vis, evis = [r.render_recipe(k, {3:reflectance}, dx_km=.5, zenith=0).rgb
                     for k in ("VIS", "EVIS")]
        self.assertGreater(evis.std(), 2.0*vis.std())
        self.assertLess(evis.max(), 250)
        # 检验 VIS 亮端通透度与 EVIS 中低反压暗 / 高反陡斜率。
        r_check = np.array([[0.58, 0.85, 0.95, 1.06]], "f4")
        vis_c = r.render_recipe("VIS", {3:r_check}, dx_km=1, zenith=0).rgb[0, :, 0]
        evis_c = r.render_recipe("EVIS", {3:r_check}, dx_km=1, zenith=0).rgb[0, :, 0]
        self.assertTrue(215 <= vis_c[1] <= 245)
        self.assertTrue(230 <= vis_c[2] <= 248)
        self.assertLessEqual(evis_c[0], round(255 * 0.44))
        self.assertGreater(int(evis_c[2]) - int(evis_c[1]), 2 * (int(vis_c[2]) - int(vis_c[1])))
        shades = r.render_recipe("VIS", {3:[[.25,.125,.01,.01]]}, dx_km=1,
                                 zenith=[[0,60,82,95]]).rgb
        self.assertEqual(shades[0,0,0], shades[0,1,0])
        self.assertEqual(shades[0,2,0], shades[0,3,0])

    def test_evis_missing_pixel(self):
        reflectance = np.full((9,9), .84, "f4")
        reflectance[4,4] = np.nan
        image = r.render_recipe("EVIS", {3:reflectance}, dx_km=.5, zenith=0).rgb
        self.assertEqual(image[4,4,0], 0)
        self.assertEqual(image[4,5,0], image[0,0,0])

    def test_pseudo_low_high_split_and_sea(self):
        t = np.tile(np.array([27,27,19,-74,-74,5], "f4"), (3,1))
        b = {7:t-[0,0,5,1,1,0], 13:t, 15:t-[0,0,1,0,6,0]}
        lat = np.zeros_like(t)
        lat[:,5] = 52
        land = np.zeros(t.shape, bool)
        land[:,0] = True
        with patch.object(r, "land_grid", return_value=land):
            gray, blue = [r.render_recipe(k, b, dx_km=2, lat=lat, lon=lat).rgb
                          for k in ("PVIS","PVISB")]
        self.assertLess(gray[1,0,0], 25)
        self.assertGreater(gray[1,2,0], 120)
        self.assertGreater(gray[1,3,0], gray[1,4,0])
        self.assertLess(gray[1,5,0], 30)
        self.assertGreater(blue[1,1,2], blue[1,1,0])
        np.testing.assert_array_equal(blue[:,0], gray[:,0])
        np.testing.assert_array_equal(blue[:,2:4], gray[:,2:4])

    def test_pseudo_cirrus_ripple_suppressed(self):
        # 暖海面上方半透明薄卷云（温度不够冷且分裂窗温差大）不应出现强浮雕波纹。
        lat = np.full((16, 32), 20, "f4")
        def pvis(temp, split):
            return r.render_recipe("PVIS", {7:temp-1, 13:temp, 15:temp-split},
                                   dx_km=2, lat=lat, lon=np.full_like(lat, 130)).rgb[:, :, 0]
        # 同温反相梯度下对比斜射光影振幅：薄卷云几乎无浮雕，深厚冷云保留明显立体感。
        grad_pos = np.tile(np.linspace(-30, -10, 32, dtype="f4"), (16, 1))
        grad_neg = grad_pos[:, ::-1]
        thin_diff = np.abs(pvis(grad_pos, 5.0).astype("f4") - pvis(grad_neg, 5.0)[:, ::-1].astype("f4")).max()
        deep_pos = np.tile(np.linspace(-80, -60, 32, dtype="f4"), (16, 1))
        deep_neg = deep_pos[:, ::-1]
        deep_diff = np.abs(pvis(deep_pos, 0.5).astype("f4") - pvis(deep_neg, 0.5)[:, ::-1].astype("f4")).max()
        self.assertLess(thin_diff, 1.0)
        self.assertGreater(deep_diff, 10.0)

    def test_teye_eyewall_gate_bd_and_ott(self):
        # 二维实战网格（>=16x16, >=240km）：暖海面无冷环不输出 Teye；冷环眼墙时 BD/OTT 均输出。
        n, dx = 80, 5.0
        axis = (np.arange(n, dtype="f4") - (n-1)/2) * dx
        dist = np.hypot(axis[:, None], axis[None, :])
        sea = np.full((n, n), 26.0, "f4")
        eyewall = np.where((dist >= 30) & (dist <= 90), -70.0, 12.0).astype("f4")
        for kind in ("BD", "OTT"):
            sea_stats = r.render_recipe(kind, {13:sea}, dx_km=dx).stats
            self.assertNotIn("Teye", sea_stats)
            self.assertEqual(sea_stats.get("Tmax"), 26.0)
            self.assertEqual(r.render_recipe(kind, {13:eyewall}, dx_km=dx).stats.get("Teye"), 12.0)
        # 中心无暖眼（均一深冷 CDO）也不输出假 Teye，并回退记录 Tmax。
        cdo = np.full((n, n), -72.0, "f4")
        for kind in ("BD", "OTT"):
            cdo_stats = r.render_recipe(kind, {13:cdo}, dx_km=dx).stats
            self.assertNotIn("Teye", cdo_stats)
            self.assertEqual(cdo_stats.get("Tmax"), -72.0)
        self.assertEqual(hd._right_stat_line("BD", {"Tmin": -88.1, "Tmax": 28.4}, 30.0),
                         "[Tmax, Tmin] = (28.4, -88.1) °C")
        self.assertEqual(hd._right_stat_line("OTT", {"Tmin": -88.1, "Teye": 22.8}, 30.0),
                         "[Teye, Tmin] = (22.8, -88.1) °C")

    def test_coast(self):
        lat, lon, _ = hd.make_grid((23.5,121), 500, 128)
        land = r.land_grid(lat,lon)
        edge = r.coastline(lat,lon)
        self.assertGreater(edge.sum(), 50)
        self.assertTrue(land[edge].all())
        self.assertFalse(r.coastline(lat,lon, np.zeros_like(land)).any())
        rgb = np.full((128,128,3), 80, "u1")
        r.overlay_coast(rgb, lat, lon)
        np.testing.assert_array_equal((rgb[:,:,0] != 80), edge)
        self.assertGreater(rgb[edge, 0].mean(), 200)
        bright = np.full((128,128,3), 235, "u1")
        r.overlay_coast(bright, lat, lon)
        np.testing.assert_array_equal((bright[:,:,0] != 235), edge)
        self.assertLess(bright[edge, 0].mean(), 100)

    def test_dapiya_layout_degree_and_grid_flag(self):
        self.assertEqual(hd._degree(0, True, 0, omit_zero_dir=True), "0°")
        self.assertEqual(hd._degree(180, False, 0, omit_zero_dir=True), "180°")
        self.assertEqual(hd._degree(-180, False, 0, omit_zero_dir=True), "180°")
        self.assertEqual(hd._degree(20, True, 0, omit_zero_dir=True), "20°N")
        self.assertEqual(hd._degree(-15, True, 0, omit_zero_dir=True), "15°S")
        self.assertEqual(hd._degree(124, False, 0, omit_zero_dir=True), "124°E")
        self.assertTrue(hd._latin_only("HIMAWARI-9 BAND13 OTT 19.45°N −10"))
        self.assertFalse(hd._latin_only("康妮 | 19.45°N"))
        with patch.object(hd, "_font", return_value="cjk") as cjk, \
             patch.object(hd, "_latin_font", return_value="latin") as latin:
            with patch.dict("os.environ", {}, clear=False):
                import os
                os.environ.pop("ZHUIFENG_FONT", None)
                self.assertEqual(hd.chart_font("Time: 2024/10/30 03:00:00Z", 18), "latin")
                self.assertEqual(hd.chart_font("康妮 | 19.45°N", 15), "cjk")
                latin.assert_called_once()
                cjk.assert_called_once()

    def test_grids_and_archive(self):
        for spec in specs.parse_specs("VIS 100, VIS 500, EVIS 2400, OTT 800, AWV 2400"):
            side = hd.side_pixels(spec)
            self.assertTrue(720 <= side <= 1600)
        lat, lon, dx = hd.make_grid(CENTER, 800, 800)
        self.assertAlmostEqual(dx, 1)
        self.assertGreater(lat[0,400], lat[-1,400])
        self.assertLess(lon[400,0], lon[400,-1])
        paths = [hd.output_path("out", "A/B", DAY+timedelta(seconds=150*i),"BD","H09",300)
                 for i in range(4)]
        self.assertEqual(len(set(paths)), 4)
        self.assertEqual(paths[1], Path("out/A_B/20261029_030230Z/A_B_20261029_030230Z_BD_H09_特写.png"))
        self.assertIn("_全景", hd.output_path("out", "", DAY, "OTT", "H09", 1800).name)
        self.assertNotIn("_全景", hd.output_path("out", "", DAY, "AWV", "H09", 1600).name)


class CliTests(OfflineTest):
    def call(self, *argv):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = hd.main([*map(str,argv), "--json", "--no-preview", "--out-dir", str(self.root / "out")])
        self.stderr = err.getvalue()
        self.assertEqual(code, 0, (out.getvalue(),err.getvalue()))
        return json.loads(out.getvalue())

    def test_local_day_png_and_skip(self):
        files = [self.write(ci.filename(DAY,b,"R302"), band=b) for b in (3,13)]
        with patch.object(r, "overlay_coast", wraps=r.overlay_coast) as coast, \
             patch.object(ci, "sample_band_bilinear", wraps=ci.sample_band_bilinear) as sample:
            frame = self.call(*files, "--center", *CENTER, "--storm-name", "台风",
                              "--specs", "all:100", "PVIS:100", "--no-coast")
            coast.assert_not_called()
            self.assertEqual(sample.call_count, 2)
        self.assertEqual(frame["utc"], "2026-10-29T03:02:30Z")
        self.assertEqual(frame["mode"], "Target")
        self.assertEqual([item["kind"] for item in frame["outputs"]], ["BD","OTT","VIS","EVIS"])
        self.assertIn("B07", str(frame["skipped"]))
        self.assertIn("缺少本地波段", str(frame["skipped"]))
        self.assertEqual(self.stderr.splitlines(), frame["skipped"])
        for path in frame["output_pngs"]:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
                self.assertEqual(im.getpixel((im.width - 1, im.height - 1)), (255, 255, 255))
                self.assertGreater(im.height, 720)

    def test_grid_flag_default_off_and_on(self):
        self.write(ci.filename(DAY, 13, "FLDK"), band=13)
        with patch.object(hd, "render_png", wraps=hd.render_png) as render:
            self.call(self.root, "--center", *CENTER, "--specs", "BD:100")
            self.assertFalse(render.call_args.kwargs["show_grid"])
            self.call(self.root, "--center", *CENTER, "--specs", "BD:100", "--grid")
            self.assertTrue(render.call_args.kwargs["show_grid"])

    def test_local_night_and_coast(self):
        night = DAY + timedelta(hours=12)
        for band in (7,8,9,10,13,15):
            self.write(ci.filename(night, band, "FLDK"), band=band)
        with patch.object(r, "overlay_coast", wraps=r.overlay_coast) as coast:
            frame = self.call("--center", *CENTER, "--specs", "PVIS:100", "PVISB:100", "AWV:100",
                              "VIS:100", "EVIS:100", self.root)
            self.assertEqual(coast.call_count, 3)
        self.assertEqual(len(frame["output_pngs"]), 3)
        self.assertEqual(len(frame["skipped"]), 2)
        self.assertTrue(all("夜间" in msg for msg in frame["skipped"]))
        self.assertIn("WVmax", frame["outputs"][-1]["stats"])

    def test_local_time_series(self):
        for i in range(1,5):
            self.write(ci.filename(DAY,3,f"R30{i}"))
        result = self.call(self.root, "--center", *CENTER, "--utc",
                           "2026-10-29T03:00Z..2026-10-29T03:05Z@2.5m", "--specs", "BD")
        self.assertEqual([f["utc"][-9:] for f in result["frames"]], ["03:00:00Z","03:02:30Z","03:05:00Z"])
        self.assertEqual(len(result["skipped"]), 3)
        self.assertIn("[2/3] 正在处理 2026-10-29T03:02:30Z…", self.stderr)

    def test_preview_once_after_rendering(self):
        self.write(ci.filename(DAY, 13, "FLDK"), band=13)
        args = [str(self.root), "--center", *map(str, CENTER), "--out-dir", str(self.root / "out"),
                "--no-coast", "--specs", "BD:100"]
        for extra in ([], ["--json"], ["--no-preview"], ["OTT:100"]):
            with (self.subTest(extra=extra), patch.object(ci, "open_preview") as preview,
                  redirect_stdout(StringIO()) as body, patch.object(hd, "render_png")):
                self.assertEqual(hd.main(args + extra), 0)
                if extra:
                    preview.assert_not_called()
                else:
                    preview.assert_called_once_with(Path(body.getvalue().strip()))

    def test_series_continues_after_failed_frame(self):
        with patch.object(ci, "fetch_scene", side_effect=[OSError("下载失败"), ci.Scene(DAY, "FLDK", "H09")]):
            data = self.call("--center", *CENTER, "--specs", "BD", "--utc", "2026-10-29T02:50Z~03:00Z@10m")
        self.assertEqual(len(data["frames"]), 2)
        self.assertIn("下载失败", data["skipped"][0])
        self.assertIn(data["skipped"][0], self.stderr)
        self.assertIn("[2/2] 正在处理 2026-10-29T03:00:00Z…", self.stderr)

    def test_simultaneous_r301_and_fldk(self):
        for mode in ("R301", "FLDK"):
            self.write(ci.filename(DAY,13,mode), band=13)
        scenes = ci.local_scenes(self.root)
        for width, expected in ((100,"Target"), (800,"FLDK")):
            jobs = list(hd._local_jobs(scenes, lambda t: (CENTER,{13},width)))
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0][1].mode, expected)

    def test_dragged_folder_and_cli_commas(self):
        folder = self.root / "一层 子目录"
        folder.mkdir()
        path = self.write(ci.filename(DAY, 7, "FLDK"), band=7)
        path.rename(folder / path.name)
        data = self.call(self.root, "--center", *CENTER, "--specs",
                         "BD,", "OTT，", "VIS", "400,", "EVIS", "400,", "AWV", "w")
        self.assertEqual(len(data["skipped"]), 5)
        self.assertEqual(data["satellite"], "H09")

    def test_online_range_mocked(self):
        def scene(utc, plan, cache, **kwargs):
            self.assertFalse(kwargs["target"])
            self.assertEqual(plan(utc), (CENTER, {3,8,9,10,13}, {3:500, 8:1600, 9:1600, 10:1600, 13:500}))
            return ci.Scene(utc, "FLDK", "H09")
        with patch.object(ci, "fetch_scene", side_effect=scene) as fetch:
            result = self.call("--center", *CENTER, "--specs", "all:500", "--no-target",
                               "--utc", "2026-10-29T03:00Z~2026-10-29T03:10Z@10m")
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(len(result["frames"]), 2)

    def test_track_stdin_and_inspect(self):
        path = self.root / "风暴.txt"
        path.write_text("2026-10-29T03:00Z 0 179\n2026-10-29T09:00Z 2 -179\n", encoding="utf8")
        data = self.call("--storm", path, "--inspect-track")
        self.assertEqual(data["disk_start_utc"], "2026-10-29T03:00:00Z")
        self.assertEqual(data["example_utc"], "2026-10-29T06:00:00Z")
        lat, lon = hd.track_center(data["track"], DAY+timedelta(hours=3))
        self.assertAlmostEqual(lat, 1.0001522971)
        self.assertAlmostEqual(lon, 179.9996952898)
        with patch.object(sys, "stdin", StringIO(json.dumps(data))):
            self.assertEqual(self.call("--track-stdin", "--inspect-track"), data)

    def test_great_circle_and_tolerance(self):
        track = {"points": [dict(utc=DAY, lat=60, lon=90),
                            dict(utc=DAY+timedelta(hours=1), lat=60, lon=180)]}
        lat, lon = hd.track_center(track, DAY+timedelta(minutes=30))
        self.assertAlmostEqual(lat, 67.7923457)
        self.assertAlmostEqual(lon, 135)
        for minutes, endpoint in ((-10, (60, 90)), (70, (60, 180))):
            self.assertEqual(hd.track_center(track, DAY+timedelta(minutes=minutes)), endpoint)
        for minutes in (-11, 71):
            with self.assertRaisesRegex(ValueError, "超出路径"):
                hd.track_center(track, DAY+timedelta(minutes=minutes))

    def test_list_storms(self):
        with patch.object(ci.hsd, "active_storms", return_value={"storms":[]}) as active:
            self.assertEqual(self.call("--list-storms"), {"storms":[]})
            active.assert_called_once_with(disk_only=True)
