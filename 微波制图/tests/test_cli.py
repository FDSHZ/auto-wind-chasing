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
