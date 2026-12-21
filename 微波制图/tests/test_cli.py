import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import weakref
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image, ImageChops, ImageDraw


PROJECT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT / "示例数据"
sys.path.insert(0, str(PROJECT))
import microwave_hd as hd
from microwave_hd import chart_font


def text_mask(text, size):
    mask = Image.new("L", (1200, 60))
    ImageDraw.Draw(mask).text((0, 0), text, font=chart_font(text, size), fill=255, anchor="lt")
    return mask.crop(mask.getbbox())


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "F18.nc"
        with h5py.File(self.path, "w") as file:
            header = file.create_group("overpass_metadata")
            header["instrument_name"], header["platform_name"] = b"SSMIS", b"DMSP F18"
            scan = file.create_group("passive_microwave/S1")
            scan["latitude"], scan["longitude"] = np.mgrid[-.1:.11:.05, 129.9:130.11:.05]
            for name in ("91.665H", "91.665V", "37.0H", "37.0V"):
                scan["TB_" + name] = np.full((5, 5), 235.)

    def test_ssmis_one_fix_real_pngs(self):
        import mw_center
        args = ["hd", str(self.path), "--center", "0", "130", "--auto-center", "--specs", "套图",
                "240", "--out-dir", str(self.folder)]
        with (patch.object(sys, "argv", args), redirect_stdout(StringIO()) as body,
              redirect_stderr(StringIO()) as err,
              patch.object(mw_center, "find_mw_center", wraps=mw_center.find_mw_center) as fix):
            self.assertEqual(hd.main() or 0, 0)
            self.assertEqual(fix.call_count, 1)
            self.assertIsNotNone(fix.call_args.args[0].low_horns)
        summary = json.loads(body.getvalue())
        outputs = summary["outputs"]
        self.assertEqual([s["band"] for s in outputs], ["91PCT", "91H", "91PCT", "91H", "37COLOR"])
        self.assertEqual([s["width_km"] for s in outputs], [240, 240, 1000, 1000, 500])
        self.assertEqual([s["smooth"] for s in outputs], [False, False, True, True, True])
        for key in ("mw_fix", "center_latlon", "center_source"):
            self.assertTrue(all(s[key] == outputs[0][key] for s in outputs))
        self.assertEqual(summary["output_pngs"], [s["output_png"] for s in outputs])
        self.assertEqual(
            [Path(p).name for p in summary["output_pngs"]],
            ["91PCT_SSMIS-F18.png", "91H_SSMIS-F18.png",
             "91PCT_SSMIS-F18_全景.png", "91H_SSMIS-F18_全景.png", "37COLOR_SSMIS-F18.png"],
        )
        self.assertEqual(len(set(summary["output_pngs"])), 5)
        for path in summary["output_pngs"]:
            with Image.open(path) as image:
                image.verify()
        self.assertEqual([s["spec"] for s in summary["skipped"]], ["10H:600"])
        self.assertIn("SSMIS", err.getvalue())

    def test_streaming_releases_old_band_and_swaths(self):
        import pps_nrt
        previous = []
        reads = []

        def read(path, channel, sensor, *, band):
            self.assertTrue(all(ref() is None for ref in previous))
            scene = original(path, channel, sensor, band=band)
            previous.append(weakref.ref(scene))
            reads.append((band, channel))
            return scene

        def fetch(*args, **kwargs):
            scene = read(self.path, kwargs["channel"], "auto", band=kwargs["band"])
            return pps_nrt.Overpass(scene, [self.path], "2024-10-29T12:00:00Z", 0)

        def render(swaths, *args):
            previous.append(weakref.ref(swaths[0].tb))
            return {}

        original = hd.read_scene
        args = ["hd", "--nrt", "--center", "0", "130", "--auto-center", "--specs", "89PCT", "89H:w",
                "37c:500p", "91V", "--out-dir", str(self.folder)]
        with (patch.object(sys, "argv", args), patch.object(hd, "fetch_overpass", fetch),
              patch.object(hd, "read_scene", read), patch.object(hd, "render_native", render),
              redirect_stdout(StringIO()) as body):
            hd.main()
        self.assertEqual(reads, [(89, "PCT"), (37, "COLOR"), (89, "V")])
        self.assertTrue(all(ref() is None for ref in previous))
        self.assertEqual([s["width_km"] for s in json.loads(body.getvalue())["outputs"]], [120, 1000, 500, 120])

    def test_single_frequency_and_no_usable_specs(self):
        path = self.folder / "single.npz"
        lat, lon = np.mgrid[-.1:.11:.05, 129.9:130.11:.05]
        np.savez(path, lat_A=lat, lon_A=lon, H_A=lat+240, V_A=lat+250, chart_center_latlon=[0, 130])
        for specs, status in ((["all:240"], 0), (["37c", "10H"], 1)):
            result = subprocess.run([sys.executable, str(PROJECT/"microwave_hd.py"), str(path),
                                     "--specs", *specs, "--out-dir", str(self.folder)],
                                    capture_output=True, encoding="utf-8")
            self.assertEqual(result.returncode, status, result.stderr)
            summary = json.loads(result.stdout)
            self.assertEqual(len(summary["outputs"]), 0 if status else 4)
            self.assertEqual(len(summary["skipped"]), 2)

    def test_specs_validation_before_reading(self):
        out = ["--out-dir", str(self.folder)]
        for flags in ([], ["--out", "bad.png"], [*out, "--layout", "comparison"], [*out, "--grid", "bad.npz"],
                      [*out, "--demo"], [*out, "--list-storms"], [*out, "--list-overpasses"],
                      ["37H:500p", *out], ["10H:w", *out], ["89H:19", *out], ["all:inf", *out],
                      ["套图 1401", *out], ["37c:nan", *out]):
            with (self.subTest(flags=flags), patch.object(sys, "argv", ["hd", "bad.nc", "--specs", "89H", *flags]),
                  redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as raised):
                hd.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--specs", err.getvalue())


class CliSmokeTests(unittest.TestCase):
    def test_color_isolated_pixel_keeps_exact_background(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path, output = folder/"isolated.npz", folder/"map.png"
        np.savez(path, lat_A=[[0.]], lon_A=[[0.]], V_A=[[220.]], H_A=[[215.]],
                 chart_center_latlon=[0., 0.])
        for flags, background in (([], [232, 236, 242]), (["--no-smooth"], [255, 255, 255])):
            argv = ["hd", str(path), "--channel", "37COLOR", "--out", str(output), *flags]
            with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body,
                  patch.object(hd, "smooth_scan_tb", wraps=hd.smooth_scan_tb) as blur):
                hd.main()
                self.assertEqual(json.loads(body.getvalue())["native_samples"], 1)
                if not flags:
                    self.assertAlmostEqual(blur.call_args.args[2], 4.5*990/500)
            with Image.open(output) as image:
                plot = np.array(image)[53:911, 89:1077]
            self.assertEqual(np.any(plot != background, axis=2).sum(), 1)

    def test_color_aliases_legend_and_native_style(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder/"color.npz"
        lon, lat = np.meshgrid([-.1, 0., .1], [-.1, 0., .1])
        np.savez(path, lat_A=lat, lon_A=lon, V_A=lat+260, H_A=lon+250,
                 chart_center_latlon=[0., 0.], overpass_utc="2026-12-15T15:12:00Z")
        for flags, smooth, labels in (
            (["--channel", "37COLOR"], True, ["Ocean", "Rain", "Strat.", "Ice"]),
            (["--channel", "36COLOR", "--zh", "--no-smooth"], False, ["海面", "暖雨", "层云", "深对流"]),
            (["--band", "37", "--channel", "COLOR", "--smooth"], True, ["Ocean", "Rain", "Strat.", "Ice"]),
        ):
            argv = ["hd", str(path), "--out-dir", str(folder), *flags]
            with (self.subTest(flags=flags), patch.object(sys, "argv", argv),
                  patch.object(hd, "smooth_scan_tb", wraps=hd.smooth_scan_tb) as blur,
                  patch.object(hd, "native_colors", side_effect=AssertionError),
                  patch.object(ImageDraw.ImageDraw, "text", autospec=True,
                               side_effect=ImageDraw.ImageDraw.text) as draw_text,
                  redirect_stdout(StringIO()) as body):
                hd.main()
                stats = json.loads(body.getvalue())
                self.assertEqual((stats["band"], stats["channel"], stats["layout"]), ("37COLOR", "COLOR", "native"))
                self.assertEqual((stats["width_km"], stats["range"], stats["value_labels"]), (500, None, 0))
                self.assertIs(stats["smooth"], smooth)
                self.assertEqual(blur.call_count, 2 if smooth else 0)
                if smooth:
                    self.assertIs(blur.call_args_list[0].args[1], blur.call_args_list[1].args[1])
                    self.assertAlmostEqual(blur.call_args.args[2], .45*11.12*990/500, places=2)
                texts = [call.args[2] for call in draw_text.call_args_list]
                self.assertIn("NRL 37 GHz Color (PCT / V / H)", texts)
                self.assertEqual([t for t in texts if t in labels], labels)
                self.assertIn("37COLOR_AMSR2", stats["output_png"])
                with Image.open(stats["output_png"]) as image:
                    legend = np.array(image)[52:912, 1100]
                # The black frame covers the two endpoints. Check one row inside.
                np.testing.assert_array_equal(legend[[858, 573, 286, 1]],
                                              [[0, 110, 0], [0, 215, 177], [124, 186, 147], [255, 110, 69]])
                np.testing.assert_array_equal(legend[143], hd.color37_rgb(241., 235.))

    def test_color_requires_37_native(self):
        for flags in (["--channel", "COLOR"], ["--band", "10", "--channel", "COLOR"],
                      ["--channel", "37COLOR", "--layout", "comparison"]):
            argv = ["hd", "missing.h5", "--out", "unused", *flags]
            with patch.object(sys, "argv", argv), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc:
                hd.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("单幅" if "comparison" in flags else "37 GHz", err.getvalue())

    def test_color_demo_grid_contains_both_polarizations(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        grid = folder/"grid.npz"
        argv = ["hd", "--demo", "--channel", "37COLOR", "--width-km", "100", "--no-smooth",
                "--out", str(folder/"demo.png"), "--grid", str(grid)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            hd.main()
        with np.load(grid) as data:
            v, h = data["tb_v"], data["tb_h"]
            np.testing.assert_array_equal(np.isfinite(v), np.isfinite(h))
            self.assertTrue(np.any(v > h))

    def test_panorama_switches_and_missing_scan_background(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path, output = folder/"wide.npz", folder/"chart.png"
        lon, lat = np.meshgrid(np.arange(-5, 6)*.05, [-.15, -.10, np.nan, .10, .15])
        np.savez(path, sensor="GMI", lat_A=lat, lon_A=lon, H_A=np.where(lon < 0, 200., 245.),
                 chart_center_latlon=[0., 0.])
        for width, flags, smooth, panorama in (
            (349, [], False, False), (350, [], True, True), (1000, [], True, True),
            (1000, ["--no-smooth"], False, True), (240, ["--smooth"], True, True),
        ):
            argv = ["hd", str(path), "--width-km", str(width), "--out", str(output), *flags]
            with (self.subTest(width=width, flags=flags), patch.object(sys, "argv", argv),
                  patch.object(hd, "draw_geo_grid", return_value=[]),
                  patch.object(hd, "add_native_labels", wraps=hd.add_native_labels) as labels,
                  patch.object(hd, "smooth_scan_tb", wraps=hd.smooth_scan_tb) as blur,
                  patch.object(hd, "project_scene", wraps=hd.project_scene) as project,
                  redirect_stdout(StringIO()) as body):
                hd.main()
                stats = json.loads(body.getvalue())
                self.assertIs(stats["smooth"], smooth)
                self.assertEqual(project.call_args.kwargs["keep_scan_gaps"], panorama)
                self.assertEqual(labels.called, not panorama)
                self.assertEqual(blur.called, smooth)
                if not panorama:
                    continue
                self.assertEqual(stats["value_labels"], 0)
                with Image.open(output) as image:
                    plot = np.array(image)[52:912, 88:1078]
                background = (232, 236, 242) if smooth else (255, 255, 255)
                np.testing.assert_array_equal(plot[430, 495], background)
                np.testing.assert_array_equal(plot[20, 20], background)
                if smooth:
                    _, owner, sigma = blur.call_args.args
                    self.assertAlmostEqual(sigma, .35 * 7.7 * 990 / width)
                    np.testing.assert_array_equal((plot[1:-1, 1:-1] == background).all(axis=2),
                                                  owner[1:-1, 1:-1] < 0)
                else:
                    colors = set(map(tuple, plot[400:460, 450:540].reshape(-1, 3)))
                    self.assertEqual(colors, {background, *map(tuple, hd.native_colors([200, 245], hd.NATIVE_RANGE))})

    def test_91_ghz_smoothing_and_low_band_opt_out(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder/"ssmis.npz"
        lon, lat = np.meshgrid([-.1, 0., .1], [-.1, 0., .1])
        np.savez(path, sensor="F18", lat_A=lat, lon_A=lon, H_A=np.full_like(lat, 220.),
                 chart_center_latlon=[0., 0.])
        for band, flags in (("91", []), ("37", ["--no-smooth"])):
            argv = ["hd", str(path), "--band", band, "--width-km", "1000", "--out", str(folder/"out.png"), *flags]
            with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body,
                  patch.object(hd, "smooth_scan_tb", wraps=hd.smooth_scan_tb) as blur):
                hd.main()
                stats = json.loads(body.getvalue())
                self.assertEqual((stats["width_km"], tuple(stats["range"])),
                                 (1000, hd.NATIVE_RANGE if band == "91" else hd.LOW_RANGES[37]))
                self.assertIs(stats["smooth"], band == "91")
                self.assertEqual(stats["value_labels"], 0)
                if band == "91":
                    self.assertAlmostEqual(blur.call_args.args[2], .35 * 14.4 * 990 / 1000)
                else:
                    blur.assert_not_called()

    def test_smooth_requires_high_native(self):
        for flags in (["--band", "10"], ["--band", "37"], ["--channel", "36H"],
                      ["--layout", "comparison"]):
            argv = ["hd", "missing.h5", "--smooth", "--out", "unused", *flags]
            with (self.subTest(flags=flags), patch.object(sys, "argv", argv),
                  redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc):
                hd.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("仅支持 89/91 GHz 单幅图", err.getvalue())

    def test_low_band_titles_ticks_and_single_band_fallback(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        path, output = tmp/"low.npz", tmp/"chart.png"
        lon, lat = np.meshgrid([-.1, 0., .1, 3.], [-.1, 0., .1])
        np.savez(path, sensor="GMI", lat_A=lat, lon_A=lon, chart_center_latlon=[0, 0],
                 H_A=np.tile([160., 175., 208.34, 310.], (3, 1)))
        for alias, width, scale, ticks, title in (
            ("10H", 600, (100, 315), range(100, 301, 25), "GPM GMI 10.65H  Tmax=208.3K"),
            ("36H", 500, (125, 300), [125, 150, 180, 200, 220, 240, 260, 280, 300], "GPM GMI 37H"),
            ("37H", 220, (125, 300), [125, 150, 180, 200, 220, 240, 260, 280, 300], "GPM GMI 37H"),
        ):
            argv = ["hd", str(path), "--auto-center", "--channel", alias, "--out", str(output)]
            if alias == "37H":
                argv += ["--width-km", "220"]
            with (self.subTest(alias=alias), patch.object(sys, "argv", argv),
                  redirect_stdout(StringIO()) as body, redirect_stderr(StringIO()) as err):
                hd.main()
                stats = json.loads(body.getvalue())
                self.assertIn("已跳过自动定心", err.getvalue())
                self.assertEqual(stats["center_source"], "file_metadata")
                self.assertEqual((stats["layout"], stats["channel"], stats["value_labels"]), ("native", "H", 0))
                self.assertEqual((stats["width_km"], tuple(stats["range"])), (width, scale))
                with Image.open(output) as image:
                    ink = ImageChops.invert(image.convert("L"))
                    header = ink.crop((88, 0, 1078, 52))
                    np.testing.assert_array_equal(header.crop(header.getbbox()), text_mask(title, 28))
                    low, high = scale
                    np.testing.assert_array_equal(np.flatnonzero(np.asarray(ink)[:, 1125]),
                                                  [52+round(859*(high-k)/(high-low)) for k in reversed(ticks)])

    def test_low_band_rejects_other_polarizations_and_layout(self):
        for flags, message in ((["--channel", "V"], "H 极化"), (["--channel", "PCT"], "H 极化"),
                               (["--layout", "comparison"], "单幅")):
            argv = ["hd", "missing.h5", "--band", "37", "--out", "unused", *flags]
            with patch.object(sys, "argv", argv), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc:
                hd.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn(message, err.getvalue())

    def test_low_band_manual_or_midpoint_without_navigation_neighbors(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder/"isolated.npz"
        np.savez(path, lat_A=[[0., 0., 0.]], lon_A=[[-1., 0., 1.]], H_A=[[155., 190., 210.]])
        for flags, source in (([], "scan_midpoint"), (["--center", "0", "1"], "manual")):
            argv = ["hd", str(path), "--band", "10", "--auto-center", "--out", str(folder/"chart.png"), *flags]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body, redirect_stderr(StringIO()):
                hd.main()
            stats = json.loads(body.getvalue())
            self.assertEqual(stats["center_source"], source)
            self.assertEqual(stats["native_samples"], 3)

    def test_low_optional_grid_does_not_reuse_89_footprint(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path, grid = folder/"low.npz", folder/"grid.npz"
        lon, lat = np.meshgrid([-.08, 0., .08], [-.1, 0., .1])
        np.savez(path, lat_A=lat, lon_A=lon, H_A=lat+180, chart_center_latlon=[0., 0.])
        argv = ["hd", str(path), "--band", "37", "--tile-width", "nominal", "--width-km", "60",
                "--out", str(folder/"chart.png"), "--grid", str(grid)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body:
            hd.main()
        stats = json.loads(body.getvalue())
        self.assertIsNone(stats["nominal_footprint_km"])
        np.testing.assert_allclose(stats["sample_spacing_km"], [8.90, 11.12], atol=.01)
        with np.load(grid) as data:
            self.assertTrue(np.isfinite(data["tb"][30, 30]))

    def render(self, *args, expected_title=None):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "chart.png"
            result = subprocess.run(
                [sys.executable, "-X", "utf8", str(PROJECT / "microwave_hd.py"),
                 *map(str, args), "--out", str(output)],
                cwd=tmp, capture_output=True, encoding="utf-8", timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with Image.open(output) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()
            with Image.open(output) as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
                if "comparison" in args:
                    bottom = image.crop((0, image.height-30, image.width, image.height))
                    self.assertGreater(len(bottom.getcolors(1000)), 1)
                    for x in (65, 609):
                        for y in (190, 794):
                            self.assertEqual(image.getpixel((x, y)), (48, 61, 71))
                            self.assertEqual(image.getpixel((x+510, y+510)), (48, 61, 71))
                            self.assertEqual(image.getpixel((x-1, y)), (255, 255, 255))
                    self.assertEqual(image.getpixel((65, 1392)), (48, 61, 71))
                    colors = image.crop((66, 795, 574, 1303)).getcolors(510**2)
                    self.assertIn((12, 20, 32), {rgb for _, rgb in colors})
                else:
                    self.assert_native_page(image, expected_title)
        return json.loads(result.stdout)

    def assert_native_page(self, image, expected_title):
        self.assertEqual(image.size, (1200, 960))
        ink = ImageChops.invert(image.convert("L"))
        for left, right in ((88, 1077), (1094, 1119)):
            for y in (52, 911):
                self.assertEqual(ink.crop((left, y, right + 1, y + 1)).getextrema(), (255, 255))
            for x in (left, right):
                self.assertEqual(ink.crop((x, 52, x + 1, 912)).getextrema(), (255, 255))
        self.assertIsNotNone(ink.crop((82, 52, 83, 912)).getbbox())
        self.assertIsNotNone(ink.crop((88, 917, 1078, 918)).getbbox())
        self.assertIsNotNone(ink.crop((88, 922, 1078, 950)).getbbox())
        self.assertIsNone(ink.crop((0, 950, image.width, image.height)).getbbox())

        title = ink.crop((0, 0, image.width, 52))
        x0, y0, x1, y1 = title.getbbox()
        self.assertAlmostEqual((x0 + x1) / 2, 583, delta=3)
        self.assertLessEqual(x1 - x0, 990)
        self.assertLessEqual(y1 - y0, 32)
        if expected_title:
            np.testing.assert_array_equal(title.crop(title.getbbox()), text_mask(expected_title, 28))

        ticks = np.flatnonzero(np.asarray(ink)[:, 1125])
        np.testing.assert_array_equal(ticks, [52 + round(859 * (320 - k) / 220)
                                              for k in range(300, 99, -25)])
        axis = ink.crop((1168, 0, image.width, image.height))
        _, top, _, bottom = axis.getbbox()
        self.assertAlmostEqual((top + bottom) / 2, 482, delta=2)
        horizontal = axis.crop(axis.getbbox()).transpose(Image.Transpose.ROTATE_270)
        np.testing.assert_array_equal(horizontal, text_mask("Brightness Temperature (K)", 22))

    def test_gmi_title_and_default_cutoff(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gmi.npz"
            np.savez(path, sensor="GMI", lat_A=[[0., 0., 0.]], lon_A=[[-0.05, 0., 0.05]],
                     H_A=[[221., 225., 225.1]], chart_center_latlon=[0., 0.])
            stats = self.render(path, expected_title="GPM GMI 89H")
            self.assertEqual(stats["value_labels"], 2)
            self.assertEqual((stats["width_km"], tuple(stats["range"])), (100, hd.NATIVE_RANGE))
            self.render(path, "--label", "Storm  12:00 UTC", expected_title="GPM GMI 89H  Storm  12:00 UTC")
            self.render(path, "--label", "Long observation label " * 5)

    def test_bundled_amsr2_hdf(self):
        stats = self.render(SAMPLES / "AMSR2_海上对流_20260126T0244Z_89GHz.h5")
        self.assertEqual(stats["layout"], "native")
        self.assertEqual(stats["product"], "JAXA AMSR2 L1B")
        self.assertEqual(stats["source_time_utc"], "2026-01-26 02:44 UTC")
        self.assertEqual(stats["center_source"], "scan_midpoint")

    def test_bundled_jelawat_npz(self):
        stats = self.render(SAMPLES / "Jelawat｜AMSR2-89GHz原采样.npz")
        self.assertEqual(stats["layout"], "native")
        self.assertEqual(stats["product"], "NPZ")
        self.assertEqual(stats["center_source"], "file_metadata")

    def test_demo_comparison(self):
        stats = self.render("--demo", "--layout", "comparison")
        self.assertEqual(stats["layout"], "comparison")
        self.assertEqual(stats["source"], "synthetic")
        self.assertGreater(stats["combined_coverage"], 0)

    def test_out_dir_naming_sanitization_and_collision(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        out_dir = folder / "出图"
        lon, lat = np.meshgrid([-.1, 0., .1], [-.1, 0., .1])
        # 1. With --storm-name containing spaces and illegal path chars.
        low = folder / "infa.npz"
        np.savez(low, sensor="AMSR2", overpass_utc="2026-10-29T14:52:00Z",
                 lat_A=lat, lon_A=lon, H_A=np.full_like(lat, 200.), chart_center_latlon=[0., 0.])
        expected_1 = out_dir / "In-fa-2026-10" / "20261029_1452Z" / "In-fa-2026-10_20261029_1452Z_10.65H_AMSR2.png"
        expected_2 = out_dir / "In-fa-2026-10" / "20261029_1452Z" / "In-fa-2026-10_20261029_1452Z_10.65H_AMSR2_2.png"
        for expected in (expected_1, expected_2):
            argv = ["hd", str(low), "--band", "10", "--storm-name", "  In-fa / 2026:10  ",
                    "--out-dir", str(out_dir)]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body, redirect_stderr(StringIO()):
                hd.main()
            stats = json.loads(body.getvalue())
            self.assertEqual(Path(stats["output_png"]), expected)
            self.assertTrue(expected.is_file())
        with Image.open(expected_1) as image:
            ink = ImageChops.invert(image.convert("L"))
            header = ink.crop((88, 0, 1078, 52))
            self.assertIsNotNone(header.getbbox())
            self.assertGreater(header.crop(header.getbbox()).width, text_mask("AMSR2 10.65H  Tmax=200.0K", 28).width)
        self.assertEqual(expected_1.read_bytes(), expected_2.read_bytes())

        # 2. Without --storm-name: flat in out_dir, comparison appends _四联, high-band >= 350 km appends _全景.
        f18 = folder / "1C.F18.SSMIS.20261215-S151200-E164429.V08.npz"
        np.savez(f18, sensor="F18", lat_A=lat, lon_A=lon, H_A=np.full_like(lat, 210.),
                 chart_center_latlon=[0., 0.])
        for extra, name in (
            (["--band", "37"], "20261215_1512Z_37H_SSMIS-F18.png"),
            (["--band", "37", "--width-km", "1000"], "20261215_1512Z_37H_SSMIS-F18_2.png"),
            (["--width-km", "349"], "20261215_1512Z_91H_SSMIS-F18.png"),
            (["--width-km", "350"], "20261215_1512Z_91H_SSMIS-F18_全景.png"),
            (["--layout", "comparison"], "20261215_1512Z_91H_SSMIS-F18_四联.png"),
        ):
            argv = ["hd", str(f18), "--out-dir", str(out_dir), *extra]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body, redirect_stderr(StringIO()):
                hd.main()
            stats = json.loads(body.getvalue())
            self.assertEqual(Path(stats["output_png"]), out_dir / name)
            self.assertTrue((out_dir / name).is_file())

        # 3. Timestamp-less file omits time segment; with --storm-name uses single slug subdir.
        plain = folder / "plain.npz"
        np.savez(plain, sensor="GMI", lat_A=lat, lon_A=lon, H_A=np.full_like(lat, 210.),
                 chart_center_latlon=[0., 0.])
        for extra, expected in (
            ([], out_dir / "89H_GMI.png"),
            (["--storm-name", "NoTime"], out_dir / "NoTime" / "NoTime_89H_GMI.png"),
        ):
            argv = ["hd", str(plain), "--out-dir", str(out_dir), *extra]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body, redirect_stderr(StringIO()):
                hd.main()
            self.assertEqual(Path(json.loads(body.getvalue())["output_png"]), expected)

        # 4. --out and --out-dir are mutually exclusive, and one is required.
        for flags in ([], ["--out", "a.png", "--out-dir", str(out_dir)]):
            with (patch.object(sys, "argv", ["hd", str(plain), *flags]),
                  redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc):
                hd.main()
            self.assertEqual(exc.exception.code, 2)

    def test_out_dir_uses_closest_scan_utc_row(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        pps = folder / "multi_row.h5"
        out_dir = folder / "out"
        lat = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]])
        lon = np.array([[120.0, 120.1], [120.0, 120.1], [120.0, 120.1]])
        with h5py.File(pps, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=GMI;StartGranuleDateTime=2026-11-01T00:00:00Z;"
            g = f.create_group("S1")
            g["Latitude"], g["Longitude"] = lat, lon
            g["Tc"] = np.full((*lat.shape, 9), 220.0)
            clock = g.create_group("ScanTime")
            clock["Year"] = [2026, 2026, 2026]
            clock["Month"] = [11, 11, 11]
            clock["DayOfMonth"] = [1, 1, 1]
            clock["Hour"] = [0, 1, 2]
            clock["Minute"] = [5, 23, 45]
            clock["Second"] = [0, 0, 0]
        argv = ["hd", str(pps), "--center", "10.0", "120.05", "--storm-name", "Test",
                "--out-dir", str(out_dir)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as body, redirect_stderr(StringIO()):
            hd.main()
        stats = json.loads(body.getvalue())
        self.assertEqual(Path(stats["output_png"]),
                         out_dir / "Test" / "20261101_0245Z" / "Test_20261101_0245Z_89H_GMI.png")
