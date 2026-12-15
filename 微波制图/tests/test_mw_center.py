import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from microwave_inputs import INSTRUMENTS, Scene, read_scene
from mw_center import _orbit_seeds, find_mw_center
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


def full_orbit(storm=True):
    lat, lon = np.meshgrid(np.linspace(-60, 60, 3337), np.linspace(176, 184, 201), indexing="ij")
    lon[lon >= 180] -= 360
    v, h = np.full_like(lat, 258.), np.full_like(lat, 218.)
    if storm:
        # A broad, weakly polarized plateau would win an unmasked cold search.
        land = (lat > -35) & (lat < -20)
        v[land], h[land] = 185-.818*6, 185-1.818*6
        core = abs(lat-18) < 2
        x = ((lon[core]-179.96+180) % 360-180)*111.195*np.cos(np.radians(18))
        y = (lat[core]-18)*111.195
        r = np.hypot(x, y)
        phase = np.arctan2(y, x)+np.log(np.maximum(1, r)/60)/np.tan(np.radians(10))
        bands = np.exp(-3*(1-np.cos(2*phase)))*np.clip((r-40)/20, 0, 1)
        pct = 275-75*np.exp(-.5*((r-32)/7)**2)-45*bands
        rain = np.clip((170-r)/60, 0, 1)
        h[core] += rain*(pct-15-h[core])
        v[core] += rain*(pct-15*.818/1.818-v[core])
    return Scene({"A": dict(lat=lat, lon=lon, V=v, H=h)}, None, INSTRUMENTS["amsr2"], "orbit")


class Center(unittest.TestCase):
    def test_orbit_dateline(self):
        scene = full_orbit()
        start = time.perf_counter()
        fix = find_mw_center(scene, None)
        self.assertLess(time.perf_counter()-start, .35)
        self.assertTrue(fix.ring_detected)
        self.assertNotEqual(fix.confidence, "low")
        dx = ((fix.center[1]-179.96+180) % 360-180)*111.195*np.cos(np.radians(18))
        self.assertLess(np.hypot(dx, (fix.center[0]-18)*111.195), 6)
        start = time.perf_counter()
        seeds = _orbit_seeds(scene)
        self.assertLess(time.perf_counter()-start, .06)
        self.assertTrue(any(lat > 0 for lat, lon in seeds))
        self.assertFalse(any(-32 < lat < -23 for lat, lon in seeds))

        argv = ["hd", "orbit.npz", "--auto-center", "--out", "chart.png"]
        with (patch.object(sys, "argv", argv), patch.object(hd, "read_scene", return_value=scene),
              patch.object(hd, "render_native", return_value={}), redirect_stdout(StringIO()) as body):
            hd.main()
        stats = json.loads(body.getvalue())
        self.assertEqual(stats["center_source"], "mw_fix")
        self.assertEqual(stats["center_latlon"], list(fix.center))

    def test_inland_mask_and_wrapped_ocean_window(self):
        # The only water near the cold cell is across the date line.
        fields = dict(lat=np.array([[12., 12., 12., -25.]]),
                      lon=np.array([[179.9, 180.1, -179.8, 170.]]),
                      V=np.array([[180., 258., 258., 150.]]),
                      H=np.array([[174., 218., 218., 144.]]))
        scene = Scene({"A": fields}, None, INSTRUMENTS["amsr2"], "orbit")
        self.assertEqual(_orbit_seeds(scene), [(12.25, 179.75)])
        fix = find_mw_center(scene)
        self.assertEqual((fix.confidence, fix.ring_detected, fix.shift_km), ("low", False, 0.))
        json.dumps(vars(fix), allow_nan=False)
        fields["valid"] = np.array([[True, False, False, True]])
        self.assertEqual(_orbit_seeds(scene), [])

    def test_quiet_orbit_and_cli_switches(self):
        scene = full_orbit(False)
        fix = find_mw_center(scene, None)
        self.assertEqual((fix.confidence, fix.ring_detected, fix.shift_km), ("low", False, 0.))
        json.dumps(vars(fix), allow_nan=False)
        warning = "整轨未检出达标热带气旋结构，已按扫描带中部出图"
        for flags, enabled in [(["--auto-center"], True), (["--no-auto-center"], False),
                               (["--auto-center", "--no-auto-center"], False),
                               (["--no-auto-center", "--auto-center"], True)]:
            argv = ["hd", "orbit.npz", "--out", "chart.png", *flags]
            with (self.subTest(flags=flags), patch.object(sys, "argv", argv),
                  patch.object(hd, "read_scene", return_value=scene),
                  patch.object(hd, "render_native", return_value={}),
                  redirect_stdout(StringIO()) as body, redirect_stderr(StringIO()) as errors):
                hd.main()
                stats = json.loads(body.getvalue())
                self.assertEqual(stats["center_source"], "scan_midpoint")
                self.assertEqual("mw_fix" in stats, enabled)
                self.assertEqual(warning in errors.getvalue(), enabled)
                if enabled:
                    self.assertEqual(stats["mw_fix"]["confidence"], "low")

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
