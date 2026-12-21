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

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from microwave_inputs import INSTRUMENTS, Scene, read_scene
from mw_center import _fields, _orbit_seeds, _search, find_mw_center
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


def sheared(warm=True):
    y, x = np.mgrid[-190:191:2, -190:191:2]
    # Low center (-28, 20), tilted high-band rain bands and ice 90 km downshear.
    def bands(dx):
        u, v = x+28-dx, y-20
        r = np.hypot(u, v)
        phase = np.arctan2(v, u)+np.log(np.maximum(1, r)/60)/np.tan(np.radians(10))
        return (np.exp(-3*(1-np.cos(2*phase)))*np.clip((r-10)/20, 0, 1)
                * np.clip((140-r)/40, 0, 1))

    ice = np.exp(-.5*((x-62)**2+(y-20)**2)/20**2)
    geo = dict(lat=18+y/111.195, lon=140+x/(111.195*np.cos(np.radians(18))))
    pct = 285-125*ice
    diff = (32-10*bands(10)*warm)*(1-.9*ice)
    rng = np.random.default_rng(7)
    high = dict(geo, V=pct-.818*diff+rng.normal(0, int(warm), x.shape),
                H=pct-1.818*diff+rng.normal(0, int(warm), x.shape))
    low = dict(geo, V=230+23*bands(0), H=165+67*bands(0))
    return Scene({"A": high}, (18, 140), INSTRUMENTS["amsr2"], "test"), low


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
    def test_local_37h_follows_high_frequency_fix(self):
        scene, low = sheared()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder/"dual.h5"
        with h5py.File(path, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=AMSR2;"
            f.attrs["chart_center_latlon"] = scene.center
            for group, horn, step in (("S5", scene.horns["A"], 1), ("S4", low, 5)):
                g = f.create_group(group)
                g["Latitude"] = horn["lat"][::step, ::step]
                g["Longitude"] = horn["lon"][::step, ::step]
                g["Tc"] = np.stack([horn[k][::step, ::step] for k in "VH"], axis=-1)
        expected = find_mw_center(read_scene(path, "PCT"), scene.center)
        args = ["hd", str(path), "--band", "37", "--auto-center", "--out", str(folder/"low.png")]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as body:
            hd.main()
        stats = json.loads(body.getvalue())
        self.assertEqual(stats["center_latlon"], list(expected.center))
        self.assertEqual(stats["center_source"], "mw_fix")
        self.assertTrue(stats["mw_fix"]["low_band_used"])
        self.assertEqual(stats["band"], "37H")
        self.assertEqual(stats["native_samples"], low["H"][::5, ::5].size)
        with h5py.File(path, "r+") as f:
            del f["S5"]
        with (patch.object(sys, "argv", args), redirect_stdout(StringIO()) as body,
              redirect_stderr(StringIO()) as err):
            hd.main()
        self.assertIn("已跳过自动定心", err.getvalue())
        self.assertEqual(json.loads(body.getvalue())["center_latlon"], list(scene.center))

    def test_shear_single_and_same_file_dual(self):
        scene, low = sheared()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"shear.h5"
            with h5py.File(path, "w") as f:
                f.attrs["FileHeader"] = "InstrumentName=AMSR2;"
                for group, horn, step in (("S5", scene.horns["A"], 1), ("S4", low, 5)):
                    g = f.create_group(group)
                    g["Latitude"] = horn["lat"][::step, ::step]
                    g["Longitude"] = horn["lon"][::step, ::step]
                    g["Tc"] = np.stack([horn[k][::step, ::step] for k in "VH"], axis=-1)
            dual = read_scene(path, "PCT")
        errors = []
        for source in (scene, dual):
            start = time.perf_counter()
            fix = find_mw_center(source, scene.center)
            self.assertLess(time.perf_counter()-start, .20)
            self.assertFalse(fix.ring_detected)
            self.assertEqual(fix.confidence, "medium")
            self.assertEqual(fix.low_band_used, source is dual)
            x = (fix.center[1]-140)*111.195*np.cos(np.radians(18))
            y = (fix.center[0]-18)*111.195
            errors.append(np.hypot(x+28, y-20))
        self.assertLess(errors[0], 13)
        self.assertLess(errors[1], errors[0])
        self.assertTrue(4 <= fix.tilt_km <= 16)
        dual.low_horns[""]["valid"] = np.zeros_like(dual.low_horns[""]["V"], dtype=bool)
        fallback = find_mw_center(dual, scene.center)
        self.assertFalse(fallback.low_band_used)
        self.assertIsNone(fallback.tilt_km)
        self.assertEqual(fallback.center, find_mw_center(scene, scene.center).center)

    def test_ssmis_shear_with_sparse_scans(self):
        scene, low = sheared()
        scene.instrument = INSTRUMENTS["f18"]
        scene.horns = {"": {k: a[::6, ::6] for k, a in scene.horns["A"].items()}}
        for use_low in (False, True):
            if use_low:
                scene.low_horns = {"": {k: a[::6, ::13] for k, a in low.items()}}
            fix = find_mw_center(scene, scene.center)
            self.assertFalse(fix.ring_detected)
            self.assertEqual(fix.low_band_used, use_low)
            x = (fix.center[1]-140)*111.195*np.cos(np.radians(18))
            y = (fix.center[0]-18)*111.195
            self.assertLess(np.hypot(x+28, y-20), 15)

    def test_isolated_ice_and_eyewall_bypass(self):
        scene, _ = sheared(False)
        fix = find_mw_center(scene, scene.center)
        self.assertEqual((fix.confidence, fix.shift_km, fix.ring_detected), ("low", 0, False))
        scene = synthetic(18, 1)
        scene.low_horns = {"": {}}  # Any attempt to grid the low band would fail.
        fix = find_mw_center(scene, scene.center)
        self.assertTrue(fix.ring_detected)
        self.assertFalse(fix.low_band_used)
        self.assertIsNone(fix.tilt_km)
        self.assertLess(np.hypot((fix.center[1]-140)*111.195*np.cos(np.radians(18))-44,
                                 (fix.center[0]-18)*111.195+28), 6)

    def test_sparse_strong_gradients(self):
        y, x = np.mgrid[-60:61, -60:61]
        angle = np.arctan2(y, x)
        phase = 2*angle + np.radians(20)
        fields = np.full((2, *x.shape), 250.)

        def score(mask):
            w = mask.astype(float)*20
            zero = np.zeros_like(w)
            gradients = w, .5*w*np.cos(phase), .5*w*np.sin(phase), zero, zero
            with patch("mw_center._gradients", return_value=gradients):
                return _search(fields, 18, 0)[2]

        # Equally strong, perfectly aligned gradients in a wedge or all octants.
        self.assertEqual(score(abs(angle) < np.pi/10), 0)
        sparse = np.hypot(x, y) >= 52
        self.assertTrue(.1 < score(sparse) < .19)
        self.assertAlmostEqual(score(x >= -60), .5)

    def test_warm_island_and_cold_cloud(self):
        scene = synthetic(18, 1)
        horn = scene.horns["A"]
        y, x = np.mgrid[-190:191:2, -190:191:2]
        island = np.hypot(x, y) <= 24
        for peak, diff, expected in [(285, 20, True), (285, 2, False), (260, 2, True)]:
            with self.subTest(peak=peak, diff=diff):
                pct = np.where(island, peak, 230.)
                pol = np.where(island, diff, 20.)
                horn["V"], horn["H"] = pct-.818*pol, pct-1.818*pol
                fix = find_mw_center(scene, scene.center)
                self.assertEqual(fix.ring_detected, expected)
                if not expected:
                    fields, _ = _fields(scene, scene.center, 95)
                    self.assertTrue(np.isnan(fields[1, 95, 95]))
                    self.assertTrue(np.isnan(fields[2, 95, 95]))
                    np.testing.assert_allclose(fields[2][np.isfinite(fields[2])], 20.)
                    np.testing.assert_allclose(fields[1][np.isfinite(fields[1])], 230-1.818*20)

    def test_polar_projection_keeps_dateline_scan(self):
        horn = dict(lat=np.array([[0., 1.], [89., 89.]]),
                    lon=np.array([[0., 1.], [179., -179.]]), H=np.full((2, 2), 250.))
        with patch.object(hd, "local_xy", wraps=hd.local_xy) as project:
            swaths, _, _ = hd.project_scene({"A": horn}, None, (89., 180.), "H", .818)
        self.assertEqual(project.call_args.args[0].shape, (1, 2))
        self.assertEqual(swaths[0].tb.shape, (1, 2))
        self.assertLess(abs(swaths[0].x).max(), 2)

    def test_orbit_dateline(self):
        scene = full_orbit()
        start = time.perf_counter()
        fix = find_mw_center(scene, None)
        self.assertLess(time.perf_counter()-start, .35)
        self.assertTrue(fix.ring_detected)
        self.assertFalse(fix.low_band_used)
        self.assertNotEqual(fix.confidence, "low")
        dx = ((fix.center[1]-179.96+180) % 360-180)*111.195*np.cos(np.radians(18))
        self.assertLess(np.hypot(dx, (fix.center[0]-18)*111.195), 6)
        scene.low_horns = {"": {}}  # Blind seeds must never touch this band.
        start = time.perf_counter()
        seeds = _orbit_seeds(scene)
        self.assertLess(time.perf_counter()-start, .06)
        scene.low_horns = None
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

    def test_nrt_adaptive_display(self):
        exposed, _ = sheared()
        deep, _ = sheared()
        for key in "VH":
            deep.horns["A"][key] -= 65
        for scene, flags, expected in (
            (exposed, [], ("H", 300, (220, 285))),
            (exposed, ["--auto-center"], ("H", 300, (220, 285))),
            (exposed, ["--channel", "PCT"], ("PCT", 160, hd.NATIVE_RANGE)),
            (exposed, ["--channel", "V"], ("V", 160, hd.NATIVE_RANGE)),
            (exposed, ["--width-km", "160"], ("PCT", 160, hd.NATIVE_RANGE)),
            (exposed, ["--width-km", "120"], ("H", 300, (220, 285))),
            (exposed, ["--width-km", "120", "--smooth"], ("PCT", 120, hd.NATIVE_RANGE)),
            (exposed, ["--smooth"], ("PCT", 160, hd.NATIVE_RANGE)),
            (exposed, ["--width-km", "240"], ("PCT", 240, hd.NATIVE_RANGE)),
            (exposed, ["--width-km", "1000"], ("PCT", 1000, hd.NATIVE_RANGE)),
            (exposed, ["--range", "150", "290"], ("PCT", 160, (150, 290))),
            (synthetic(18, 1), ["--auto-center"], ("PCT", 160, hd.NATIVE_RANGE)),
            (deep, [], ("PCT", 160, hd.NATIVE_RANGE)),
        ):
            orbit = SimpleNamespace(scene=scene, paths=[Path("test.h5")], distance_km=1.,
                                    overpass_utc="2026-01-01T00:00:00Z")
            argv = ["hd", "--nrt", "--center", "18", "140", "--out", "chart.png", *flags]
            with (self.subTest(flags=flags, channel=expected[0]), patch.object(sys, "argv", argv),
                  patch.object(hd, "fetch_overpass", return_value=orbit) as fetch,
                  patch.object(hd, "render_native", return_value={}) as render, redirect_stdout(StringIO()) as body):
                hd.main()
                stats = json.loads(body.getvalue())
                requested = float(flags[flags.index("--width-km")+1]) if "--width-km" in flags else 160
                self.assertEqual(fetch.call_args.kwargs["width_km"], requested)
                args = render.call_args.args[5]
                self.assertEqual((stats["channel"], render.call_args.args[1], tuple(args.range)), expected)
                if "--auto-center" not in flags:
                    self.assertEqual(stats["center_latlon"], [18, 140])
                    self.assertNotIn("mw_fix", stats)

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
                if not options:
                    self.assertIsNone(scene.low_horns)
                start = time.perf_counter()
                find_mw_center(scene, stats["center_latlon"])
                self.assertLess(time.perf_counter()-start, .2)
