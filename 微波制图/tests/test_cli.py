import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageChops, ImageDraw


PROJECT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT / "示例数据"
sys.path.insert(0, str(PROJECT))
from microwave_hd import chart_font


def text_mask(text, size):
    mask = Image.new("L", (1200, 60))
    ImageDraw.Draw(mask).text((0, 0), text, font=chart_font(text, size), fill=255, anchor="lt")
    return mask.crop(mask.getbbox())


class CliSmokeTests(unittest.TestCase):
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
