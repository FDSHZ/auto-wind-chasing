import argparse
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import center_fix
import dvorak_rules as rules
import hsd_inputs as hsd
from circulation_center import solve_center


class Circulation(unittest.TestCase):
    def test_stream_segments(self):
        args = argparse.Namespace(center=[0., 140.], cache=None)
        references = []
        times = []

        def read(path):
            self.assertTrue(all(ref() is None for ref in references))
            batch.assert_called_once()
            raw = np.zeros((2, 2))
            references.append(weakref.ref(raw))
            times.append(path.split("/")[-2])
            return {}, raw

        with patch.object(hsd, "fetch_many", side_effect=lambda urls, *a, **kw: urls) as batch, patch.object(
                hsd, "read_hsd", side_effect=read), patch.object(
                hsd, "sample", new=lambda frames, lat, lon: np.zeros_like(lat)):
            center_fix.cloud_frames(args, "2024-01-01T00:00Z", [], True)
        expected = [hsd.segment_url(rules.instant(utc), band, seg)
                    for utc in ("2023-12-31T23:40Z", "2023-12-31T23:50Z", "2024-01-01T00:00Z")
                    for band in ((4,) if "T00:" in utc else (13, 4)) for seg in (5, 6)]
        batch.assert_called_once_with(expected, args.cache, max_workers=4)
        self.assertEqual(times, ["2340"]*4+["2350"]*4+["0000"]*2)
        self.assertTrue(all(ref() is None for ref in references))

    def test_stream_full_disk_and_boundary(self):
        args = argparse.Namespace(center=[0., 140.], cache=None)
        early_slots = ("2016-07-06T05:40Z", "2016-07-06T05:50Z", "2016-07-06T06:00Z")
        with patch.object(hsd, "fetch_many", side_effect=lambda urls, *a, **kw: urls) as batch, patch.object(
                hsd, "read_hsd", return_value=({}, np.zeros((2, 2)))), patch.object(
                hsd, "sample", new=lambda frames, lat, lon: np.zeros_like(lat)):
            center_fix.cloud_frames(args, "2016-07-06T06:00Z", [], True)
        expected = [hsd.segment_url(rules.instant(utc), band, None)
                    for utc in early_slots
                    for band in ((4,) if "06:00" in utc else (13, 4))]
        batch.assert_called_once_with(expected, args.cache, max_workers=4)

        with patch.object(hsd, "fetch_many", side_effect=lambda urls, *a, **kw: urls) as batch, patch.object(
                hsd, "read_hsd", return_value=({}, np.zeros((2, 2)))), patch.object(
                hsd, "sample", new=lambda frames, lat, lon: np.zeros_like(lat)):
            center_fix.cloud_frames(args, "2019-12-09T18:20Z", [], False)
        expected_mix = [
            hsd.segment_url(rules.instant("2019-12-09T18:00Z"), 13, None),
            hsd.segment_url(rules.instant("2019-12-09T18:00Z"), 7, None),
            *[hsd.segment_url(rules.instant("2019-12-09T18:10Z"), b, s) for b in (13, 7) for s in (5, 6)],
            *[hsd.segment_url(rules.instant("2019-12-09T18:20Z"), 7, s) for s in (5, 6)],
        ]
        batch.assert_called_once_with(expected_mix, args.cache, max_workers=4)

    def test_both_hemispheres(self):
        angle = np.arange(72)*np.pi/36
        radius = np.repeat([30, 65, 100], 24).reshape(3, 24).T.ravel()
        x, y = radius*np.cos(angle)+24, radius*np.sin(angle)-17
        for sign in (1, -1):
            direction = angle+sign*np.radians(107)
            speed = np.where(x > 24, 30, 6)
            result = solve_center(x, y, speed*np.cos(direction), speed*np.sin(direction),
                                  lat=sign*18, guess_center=(5, -5))
            self.assertLessEqual(np.linalg.norm(np.array(result.center)-[24, -17]), 4)
            self.assertEqual(result.confidence, "high")
            self.assertEqual(result.quadrants, 4)

    def test_western_arc_focus_and_confidence(self):
        for span in (150, 165, 180, 60, 74):
            with self.subTest(span=span):
                theta = np.radians(np.linspace(180-span/2, 180+span/2, 60))
                wind = theta+np.radians(107)
                fit = solve_center(100*np.cos(theta), 100*np.sin(theta),
                                   np.cos(wind), np.sin(wind), lat=18, guess_center=(-35, 5))
                self.assertLess(np.hypot(*fit.center), 10.)
                self.assertEqual(fit.confidence, "low" if span < 75 else "medium")

    def test_twilight_in_any_frame(self):
        args = argparse.Namespace(center=[15, 140])
        for angles in ([86]*3, [81, 82, 83], [91, 93, 94]):
            with patch.object(center_fix, "solar_zenith", side_effect=angles), patch.object(center_fix, "cloud_frames") as read:
                result = center_fix.vis_fix(args, "2024-09-06T00:00Z", [])
                self.assertEqual(result, dict(used=False, reason="twilight"))
                read.assert_not_called()

    def test_corrupt_segment_refresh_once(self):
        args = argparse.Namespace(center=[15, 140], cache=None)
        field = np.ones((7, 7))
        with patch.object(hsd, "grid", return_value=(field, field)), patch.object(
                hsd, "required_segments", return_value=[4]), patch.object(
                hsd, "fetch_many", side_effect=lambda urls, *a, **kw: urls) as batch, patch.object(
                hsd, "fetch") as fetch, patch.object(
                hsd, "read_hsd", side_effect=[EOFError(), *range(5)]), patch.object(
                hsd, "sample", return_value=field):
            self.assertEqual(len(center_fix.cloud_frames(args, "2024-09-06T00:00Z", [], False)), 3)
            urls = batch.call_args.args[0]
            self.assertEqual(sum("_B07_" in url for url in urls), 3)
            fetch.assert_called_once_with(urls[0], args.cache, refresh=True)

    def test_trades(self):
        x, y = np.mgrid[10:120:5, -100:100:10]
        self.assertEqual(solve_center(x, y, -10, 1, lat=12).confidence, "low")

    def test_wide_swath(self):
        x, y = np.mgrid[-400:401:12, -400:401:12]
        angle = np.arctan2(y+18, x-30)+np.radians(107)
        local = np.hypot(x-30, y+18) < 135
        result = solve_center(x, y, np.where(local, 10*np.cos(angle), -9),
                              np.where(local, 10*np.sin(angle), 1), lat=18)
        self.assertLess(np.linalg.norm(np.subtract(result.center, [30, -18])), 5)
        self.assertEqual(result.confidence, "high")
        self.assertLess(result.n_vectors, x.size//4)

    def test_empty_local_support(self):
        x = np.repeat([-190., 190.], 7)
        self.assertEqual(solve_center(x, 100, 0, np.sign(x), lat=20).confidence, "low")

    def test_mask(self):
        ir = np.full((15, 15), 10.)
        for cold in (-36., -15., np.nan):
            ir[7, 7] = cold
            for day in (True, False):
                with self.subTest(cold=cold, day=day):
                    field = center_fix.low_cloud(np.ones_like(ir), ir, day)
                    self.assertTrue(np.isnan(field[6:9, 6:9]).all())
                    self.assertEqual(np.isnan(field).sum(), 9)
                    self.assertEqual(field[0, 0], 1 if day else -9)

    def test_warm_background(self):
        for background, minimum in ((16., -6.), (28., -2.), (3., -12.), (-8., -10.)):
            with self.subTest(background=background):
                ir = np.full((16, 16), background)
                ir[0, 0] = 30.  # A lone warm pixel cannot establish a background.
                ir[4, 4], ir[10, 10] = minimum-.1, minimum
                field = center_fix.low_cloud(np.ones_like(ir), ir, True)
                self.assertTrue(np.isnan(field[4, 4]))
                self.assertEqual(field[10, 10], 1.)
        ir.fill(np.nan)
        self.assertTrue(np.isnan(center_fix.low_cloud(np.ones_like(ir), ir, False)).all())
        ir[3:8, 3:8] = -8.
        ir[10:13, 10:13] = 25.
        self.assertTrue(np.isnan(center_fix.low_cloud(np.ones_like(ir), ir, False)[5, 5]))
        self.assertEqual(center_fix.low_cloud(ir+4., ir, False)[5, 5], 4.)

    def test_day_motion_with_isolated_mask_holes(self):
        texture = np.random.default_rng(25).normal(size=(16, 16))
        images = [np.roll(texture, (-i, 2*i), axis=(0, 1)) for i in range(3)]
        for frame in images:
            frame[1::2, 1::4] = np.nan  # 32 isolated holes (12.5%).
        vec = center_fix.cloud_vectors(images, True)
        self.assertEqual(vec.shape, (5, 1))
        np.testing.assert_allclose(vec[2:4, 0], [16/3, 8/3], atol=.2)

    def test_phase(self):
        rng = np.random.default_rng(25)
        a = rng.normal(size=(96, 96))
        b, c = [np.roll(a, (-i, 2*i), axis=(0, 1)) for i in (1, 2)]
        vec = center_fix.cloud_vectors([a, b, c], True)
        self.assertGreater(vec.shape[1], 80)
        np.testing.assert_allclose(np.diff(np.unique(vec[0])), 9.6)
        self.assertTrue(np.all(np.isfinite(vec[4]) & (vec[4] > 0)))
        np.testing.assert_allclose(np.median(vec[2:4], axis=1), [16/3, 8/3], atol=.2)
        for bad in (a, rng.normal(size=a.shape), np.zeros_like(a)):
            self.assertLess(center_fix.cloud_vectors([a, b, bad], True).shape[1], 3)


class Waterfall(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(center=[15., 140.], local=["B13"], utc="2024-03-20T03:00Z",
                                       pattern="auto", no_auto_eye=False, search=45, storm=None,
                                       output=None, vis_fix=True, mw_fix=False)
        self.err = StringIO()
        self.enterContext(redirect_stderr(self.err))
        meta = {"band_num": 13, "segment_num": 4}
        self.enterContext(patch.object(hsd, "read_hsd", return_value=(meta, None)))
        self.segments = self.enterContext(patch.object(hsd, "required_segments", return_value=[4]))
        self.enterContext(patch.object(hsd, "sample", return_value=np.full((61, 61), -65.)))
        self.enterContext(patch.object(hsd, "grid", return_value=(None, None)))
        self.find = self.enterContext(patch.object(dt, "find_eye", return_value=None))
        self.frames = self.enterContext(patch.object(center_fix, "cloud_frames"))

    def measure(self):
        return dt.measure(self.args, argparse.ArgumentParser())[0]

    def test_eye_first(self):
        self.find.return_value = (30, 30)
        with patch.object(dt, "eye", return_value=dict(pattern="eye", CF=5.)):
            self.assertEqual(self.measure()["vis_fix"], dict(used=False, reason="infrared_eye"))
        self.frames.assert_not_called()

    def test_microwave(self):
        self.args.mw_fix = True
        with patch.object(center_fix, "microwave_fix", return_value=dict(used=True, advected_center=[15, 141])):
            self.assertEqual(self.measure()["vis_fix"], dict(used=False, reason="microwave_fix"))
        self.frames.assert_not_called()

    def test_ascat_priority(self):
        self.args.ascat_fix = self.args.mw_fix = True
        with patch.object(center_fix, "ascat_fix", return_value=dict(used=True, advected_center=[15, 141])) as fix, patch.object(
                center_fix, "microwave_fix") as mw:
            report = self.measure()
            self.assertEqual(report["center"], [15, 141])
            self.assertTrue(dt.frame_inputs(report)["ascat_fix"]["used"])
            self.assertEqual(self.find.call_args.args[2], 15)
            self.assertEqual(report["vis_fix"]["reason"], "ascat_fix")
            mw.assert_not_called()
            self.find.return_value = (30, 30)
            with patch.object(dt, "eye", return_value=dict(pattern="eye", CF=5.)):
                self.assertEqual(self.measure()["ascat_fix"]["reason"], "infrared_eye")
            fix.assert_called_once()
            self.find.return_value = None
            fix.return_value = dict(used=False, reason="low_confidence")
            mw.return_value = dict(used=True, advected_center=[15, 142])
            self.assertEqual(self.measure()["center"], [15, 142])

    def test_supplement_failure(self):
        self.args.cache = None
        self.segments.return_value = [3, 4]
        with patch.object(hsd, "fetch", side_effect=TimeoutError()), patch.object(
                center_fix, "vis_fix", return_value=dict(used=True, raw_center=[15.5, 140.])):
            report = self.measure()
        self.assertEqual(report["center"], self.args.center)
        self.assertEqual(report["vis_fix"]["reason"], "infrared_unavailable")

    def test_invalid_cli(self):
        for options in (["--band", "7"], ["--local", "file"],
                        ["--local", "file", "--utc", "2024-01-01"]):
            with patch.object(sys, "argv", ["dt", "--vis-fix", "--center", "12", "140", *options]):
                with self.assertRaises(SystemExit):
                    dt.main()
        self.assertEqual(self.err.getvalue().count("error: --"), 3)

    def test_cdo_and_failure(self):
        self.frames.return_value = [np.full((64, 64), np.nan)]*3
        report = self.measure()
        self.assertEqual(report["center"], self.args.center)
        self.assertEqual(report["vis_fix"]["reason"], "insufficient_vectors")
        self.frames.side_effect = TimeoutError()
        self.assertEqual(self.measure()["vis_fix"]["reason"], "unavailable")
        self.assertEqual(len(self.err.getvalue().splitlines()), 2)

    def test_sun_and_history(self):
        self.assertLess(center_fix.solar_zenith("2024-03-20T12:00Z", 0, 0), 5)
        self.assertGreater(center_fix.solar_zenith("2024-03-20T00:00Z", 0, 0), 175)
        theta = np.arange(36)*np.pi/18
        vec = [50*np.cos(theta)+20, 50*np.sin(theta), -np.sin(theta+.3), np.cos(theta+.3)]
        for z, mode in [(82., "day_b04"), (93., "night_b07_b13")]:
            with patch.object(center_fix, "solar_zenith", return_value=z), patch.object(
                    center_fix, "cloud_vectors", return_value=vec):
                report = self.measure()
            self.assertEqual(report["vis_fix"]["mode"], mode)
            self.assertEqual(report["center"], report["vis_fix"]["raw_center"])
            self.assertEqual(dt.frame_inputs(report)["vis_fix"], report["vis_fix"])
            self.assertEqual(self.find.call_args.args[2], 15)
