import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT / "示例数据"


class CliSmokeTests(unittest.TestCase):
    def render(self, *args):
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
                bottom = image.crop((0, image.height-30, image.width, image.height))
                self.assertGreater(len(bottom.getcolors(1000)), 1)
                if "comparison" in args:
                    for x in (65, 609):
                        for y in (190, 794):
                            self.assertEqual(image.getpixel((x, y)), (48, 61, 71))
                            self.assertEqual(image.getpixel((x+510, y+510)), (48, 61, 71))
                            self.assertEqual(image.getpixel((x-1, y)), (255, 255, 255))
                    self.assertEqual(image.getpixel((65, 1392)), (48, 61, 71))
                    colors = image.crop((66, 795, 574, 1303)).getcolors(510**2)
                    self.assertIn((12, 20, 32), {rgb for _, rgb in colors})
        return json.loads(result.stdout)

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
