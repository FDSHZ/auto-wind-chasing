import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from microwave_inputs import INSTRUMENTS, Scene, read_scene
from mw_center import find_mw_center
import microwave_hd as hd


def synthetic(lat, spin, cut=False):
    axis = np.arange(-190, 191, 2)
    x, y = np.meshgrid(axis, axis)
    dx, dy = x-44, y+28
    r = np.hypot(dx, dy)
    phase = np.arctan2(dy, dx) + spin*np.log(np.maximum(1, r)/60)/np.tan(np.radians(10))
    bands = np.exp(-3*(1-np.cos(2*phase))) * np.clip((r-40)/20, 0, 1)
    pct = 275-75*np.exp(-.5*((r-32)/7)**2)-45*bands
    if cut:
        pct[x < 38] = np.nan
    h = pct-15
    fields = dict(lat=lat+y/111.195, lon=140+x/(111.195*np.cos(np.radians(lat))),
                  H=h, V=(pct+.818*h)/1.818)
    return Scene({"A": fields}, (lat, 140), INSTRUMENTS["amsr2"], "synthetic")


class Center(unittest.TestCase):
    def test_hemispheres(self):
        for spin in (1, -1):
            lat = 18*spin
            scene = synthetic(lat, spin)
            start = time.perf_counter()
            fix = find_mw_center(scene, scene.center)
            self.assertLess(time.perf_counter()-start, .2)
            self.assertTrue(fix.ring_detected)
            x = (fix.center[1]-140)*111.195*np.cos(np.radians(lat))
            y = (fix.center[0]-lat)*111.195
            self.assertLess(np.hypot(x-44, y+28), 6)
            opposite = synthetic(lat, -spin)
            self.assertGreater(fix.score, find_mw_center(opposite, opposite.center).score)

    def test_edge(self):
        scene = synthetic(18, 1, True)
        fix = find_mw_center(scene, scene.center)
        self.assertEqual((fix.confidence, fix.center, fix.shift_km), ("low", scene.center, 0.))

    def test_equator(self):
        for spin in (-1, 1):
            scene = synthetic(0, spin)
            fix = find_mw_center(scene, scene.center)
            self.assertTrue(fix.ring_detected)
            self.assertLess(np.hypot((fix.center[1]-140)*111.195-44, fix.center[0]*111.195+28), 6)

    def test_nrt_preserves_display_channel(self):
        scene = synthetic(18, 1)
        orbit = SimpleNamespace(scene=scene, paths=[Path("test.h5")], distance_km=1.,
                                overpass_utc="2026-01-01T00:00:00Z")
        argv = ["hd", "--nrt", "--auto-center", "--center", "18", "140",
                "--channel", "H", "--out", "chart.png"]
        with (patch.object(sys, "argv", argv), patch.object(hd, "fetch_overpass", return_value=orbit) as fetch,
              patch.object(hd, "render_native", return_value={}), redirect_stdout(StringIO()) as body):
            hd.main()
        stats = json.loads(body.getvalue())
        self.assertEqual(fetch.call_args.kwargs["channel"], "PCT")
        self.assertEqual(stats["channel"], "H")
        self.assertEqual(stats["center_latlon"], stats["mw_fix"]["center"])
        self.assertEqual(stats["mw_fix"]["overpass_utc"], orbit.overpass_utc)

    def test_local_cli(self):
        cases = [(next((ROOT/"示例数据").glob("AMSR2*.h5")), [])]
        for path in (ROOT/"缓存").glob("1C.F18.*20261214-S144917*RT-NC"):
            cases.append((path, ["--center", "-10.5", "-165.4"]))
        with tempfile.TemporaryDirectory() as folder:
            for path, options in cases:
                png = Path(folder)/(path.name+".png")
                result = subprocess.run([sys.executable, str(ROOT/"microwave_hd.py"), str(path),
                                         "--auto-center", "--out", str(png), *options],
                                        check=True, capture_output=True, text=True)
                stats = json.loads(result.stdout)
                self.assertEqual(stats["mw_fix"]["sensor"], stats["sensor"])
                if options:
                    self.assertEqual(stats["mw_fix"]["overpass_utc"], "2026-12-14T15:19:24.604Z")
                self.assertTrue(png.stat().st_size)
                scene = read_scene(path, "PCT")
                start = time.perf_counter()
                find_mw_center(scene, stats["center_latlon"])
                self.assertLess(time.perf_counter()-start, .2)
