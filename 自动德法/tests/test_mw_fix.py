import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import ascat_nrt
import center_fix
import dvorak_rules as rules
import hsd_inputs as hsd


class Microwave(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(center=[0., 140.], local=["B13"], utc="2026-01-02T12:00Z",
                                       pattern="auto", no_auto_eye=False, search=45, storm=None,
                                       history_file=None, output=None, mw_fix=True, mw_hours=6.)
        self.fix = SimpleNamespace(center=(0., 141.), sensor="f18", confidence="high",
                                   ring_detected=True, overpass_utc="2026-01-02T10:00Z")
        self.pps = Mock()
        self.pps.fetch_overpass.return_value = SimpleNamespace(scene=object(), paths=[],
                                                               overpass_utc=self.fix.overpass_utc)
        self.mw = Mock()
        self.mw.find_mw_center.return_value = self.fix
        self.enterContext(patch.dict(sys.modules, pps_nrt=self.pps, mw_center=self.mw))
        self.enterContext(patch.object(hsd, "read_hsd", return_value=({"band_num": 13}, None)))
        self.sample = self.enterContext(patch.object(hsd, "sample", return_value=np.full((61, 61), -65.)))
        self.enterContext(patch.object(hsd, "grid", return_value=(None, None)))
        self.find = self.enterContext(patch.object(dt, "find_eye", return_value=None))
        self.fixed_eye = dt.eye
        self.eye = self.enterContext(patch.object(dt, "eye", return_value=None))

    def test_listing_cache(self):
        pps = self.pps
        pps.HALF_WIDTH = dict.fromkeys("ABCDE")
        barrier = threading.Barrier(5, timeout=5)

        def load(path):
            barrier.wait()
            return [path]

        original = pps.listing = Mock(side_effect=load)

        def search(*args, **kwargs):
            for folder in pps.HALF_WIDTH:
                lines = pps.listing(folder+"/")
                self.assertEqual(lines, [folder+"/"])
                lines.clear()

        pps.fetch_overpass.side_effect = search
        with patch.dict(center_fix._PPS_CACHE, clear=True), patch.object(center_fix, "monotonic") as clock, patch.object(
                center_fix, "search_windows", side_effect=lambda now, center, *_: [(now, center, 1)]*2):
            for stamp, email, expected in [(0, "a", 5), (10, "b", 10), (179, "a", 10), (180, "a", 15)]:
                clock.return_value = stamp
                pps.pps_email.return_value = email
                utc = (rules.instant(self.args.utc) + stamp*rules.HOUR).isoformat()
                self.assertEqual(center_fix.microwave_fix(self.args, utc)["reason"], "no_overpass")
                self.assertIs(pps.listing, original)
                self.assertEqual(original.call_count, expected)
            self.assertEqual(pps.fetch_overpass.call_count, 8)
            pps.fetch_overpass.side_effect = TimeoutError()
            self.assertEqual(center_fix.microwave_fix(self.args, utc)["reason"], "network_or_data_error")
            self.assertIs(pps.listing, original)

    def test_failed_directory_retries_original(self):
        self.pps.HALF_WIDTH = {"GMI": 693}
        original = self.pps.listing = Mock(side_effect=TimeoutError())
        self.pps.fetch_overpass.side_effect = lambda *a, **kw: self.pps.listing("GMI/")
        with patch.dict(center_fix._PPS_CACHE, clear=True):
            result = center_fix.microwave_fix(self.args, self.args.utc)
        self.assertEqual(result["reason"], "network_or_data_error")
        self.assertEqual(original.call_count, 2)
        self.assertIs(self.pps.listing, original)

    def run_frame(self):
        return dt.measure(self.args, argparse.ArgumentParser())[0]

    def test_optional_low_band_diagnostics(self):
        legacy = center_fix.microwave_fix(self.args, self.args.utc)
        self.assertNotIn("low_band_used", legacy)
        self.assertNotIn("tilt_km", legacy)
        for used, tilt in [(False, None), (True, 32.)]:
            self.fix.low_band_used, self.fix.tilt_km = used, tilt
            info = center_fix.microwave_fix(self.args, self.args.utc)
            self.assertIs(info["low_band_used"], used)
            self.assertEqual(info["tilt_km"], tilt)

    def test_eye_first(self):
        self.eye.return_value = dict(pattern="eye", CF=5.)
        self.find.return_value = (30, 30)
        report = self.run_frame()
        self.assertEqual(report["mw_fix"], dict(used=False, reason="infrared_eye"))
        self.pps.fetch_overpass.assert_not_called()

    def test_early_eye_does_not_skip_auxiliary_fix(self):
        self.eye.return_value = dict(pattern="eye", CF=5.)
        self.find.return_value = (30, 30)
        self.args.storm = "test"
        history = [dict(utc="2026-01-02T06:00Z", FT=1.5)]
        with patch.object(center_fix, "fix_history", return_value=history):
            report = self.run_frame()
        self.find.assert_not_called()
        self.assertTrue(report["mw_fix"]["used"])
        self.assertEqual(report["center_source"], "mw_archer")
        self.assertEqual(report["pattern"], "shear")
        self.assertIn("eye", report["auto_patterns"])

    def test_motion_only_without_eligible_anchor(self):
        now = rules.instant(self.args.utc)
        for hour, expected in [(9, 141.), (8, 141.2)]:
            rows = [dict(utc=f"2026-01-02T{hour:02}:00Z", center=[0, 140.8])]
            info = center_fix.advect_fix(self.fix, now, rows, motion=(0., 0.))
            self.assertAlmostEqual(info["advected_center"][1], expected)

    def test_no_history(self):
        report = self.run_frame()
        self.assertEqual(report["center"], [0., 141.])
        self.assertEqual(report["mw_fix"]["motion"], "no_history")
        self.assertEqual(report["pattern"], "embc")
        self.assertEqual(self.sample.call_count, 2)
        self.pps.fetch_overpass.assert_called_once_with(self.args.center, utc=self.args.utc,
                                                        window_hours=6., channel="PCT")

    def test_history_and_replay_inputs(self):
        rows = [dict(utc="2026-01-02T04:00Z", center=[0, 140], FT=4.),
                dict(utc="2026-01-02T06:00Z", center=[0, 138], FT=4., backfilled=True),
                dict(utc="2026-01-02T08:00Z", center=[0, 139], FT=4.)]
        with tempfile.TemporaryDirectory() as folder:
            self.args.history_file = Path(folder)/"track.json"
            self.args.history_file.write_text(json.dumps(rows), encoding="utf8")
            report = self.run_frame()
            info = report["mw_fix"]
            self.assertEqual(info["anchor_utc"], rows[-1]["utc"])
            self.assertEqual(info["motion"], "capped")
            self.assertAlmostEqual(report["center"][1], 141 + np.degrees(130/hsd.EARTH_KM))
            self.assertEqual(info["dt_hours"], 2.)
            inputs = dict(dt.frame_inputs(report), trend="D")
            rules.record("test", inputs, directory=Path(folder))
            _, saved = rules.load_history("test", directory=Path(folder))
            self.assertEqual(saved[-1]["inputs"]["mw_fix"], info)

    def test_speed_limit_and_reverse_time(self):
        now = rules.instant("2026-01-02T09:00Z")
        rows = [dict(utc="2026-01-02T07:00Z", center=[0, 137])]
        info = center_fix.advect_fix(self.fix, now, rows)
        self.assertEqual(info["speed_kmh"], 65.)
        x, y = hsd.local_xy(*info["advected_center"], *self.fix.center)
        self.assertAlmostEqual(x, -65.)
        self.assertAlmostEqual(y, 0.)

    def test_moving_pass_coverage_and_return(self):
        now = rules.instant(self.args.utc)
        when = now-5*rules.HOUR
        self.args.mw_hours = self.args.ascat_hours = 5.

        def track(hours):
            return list(map(float, hsd.xy_to_latlon(0., 36*hours, *self.args.center)))

        self.fix.center = track(-5)
        self.fix.overpass_utc = when.isoformat()
        orbit = self.pps.fetch_overpass.return_value
        orbit.overpass_utc = self.fix.overpass_utc

        def covered(ref, center, half):
            offset = (ref-now)/rules.HOUR
            np.testing.assert_allclose(center, track(offset), atol=1e-6)
            return abs(when-ref) <= half*rules.HOUR and np.hypot(
                *hsd.local_xy(*center, *self.fix.center)) <= 40

        def fetch(center, *, utc, window_hours, channel):
            if covered(rules.instant(utc), center, window_hours):
                return orbit
            raise ValueError("no coverage")

        def retrieve(ref, center, half, search, *, center_at, **kwargs):
            if covered(ref, center, half):
                np.testing.assert_allclose(center_at((when-ref)/rules.HOUR), self.fix.center, atol=1e-6)
                summary = dict(raw_center=self.fix.center, confidence="high",
                               overpass_utc=when.isoformat())
                return dict(summary=summary, when=when), None
            return None, "insufficient_coverage"

        self.pps.fetch_overpass.side_effect = fetch
        rows = [dict(utc=(now-h*rules.HOUR).isoformat(), center=track(-h), FT=3.)
                for h in (10, 7.5)]
        for history in (rows, rows[-1:]):
            with patch.object(center_fix, "fix_history", return_value=history), patch.object(
                    ascat_nrt, "retrieve", side_effect=retrieve):
                mw = center_fix.microwave_fix(self.args, self.args.utc)
                np.testing.assert_allclose(self.mw.find_mw_center.call_args.args[1], track(-5), atol=1e-6)
                for info in (mw, center_fix.ascat_fix(self.args, self.args.utc),
                             center_fix.advect_fix(self.fix, now, history)):
                    self.assertAlmostEqual(info["speed_kmh"], 36.)
                    np.testing.assert_allclose(info["advected_center"], self.args.center, atol=1e-6)

    def test_single_anchor_near_pass(self):
        now = rules.instant(self.args.utc)
        anchor = list(map(float, hsd.xy_to_latlon(0., -90., *self.args.center)))
        rows = [dict(utc=(now-2.5*rules.HOUR).isoformat(), center=anchor)]
        self.fix.center = hsd.xy_to_latlon(0., -72., *self.args.center)
        with patch.object(center_fix, "fix_history", return_value=rows):
            info = center_fix.microwave_fix(self.args, self.args.utc)
        self.assertAlmostEqual(info["speed_kmh"], 36.)
        np.testing.assert_allclose(info["advected_center"], self.args.center, atol=1e-6)

    def test_anchor_after_pass_and_eye_backfill(self):
        now = rules.instant(self.args.utc)
        self.fix.overpass_utc = (now-5*rules.HOUR).isoformat()
        self.fix.center = hsd.xy_to_latlon(-180, 0, *self.args.center)
        anchor = list(map(float, hsd.xy_to_latlon(-90, 0, *self.args.center)))
        rows = [dict(utc=(now-2.5*rules.HOUR).isoformat(), center=anchor,
                     inputs=dict(center_source="ir_eye"), backfilled=True)]
        result = center_fix.advect_fix(self.fix, now, rows)
        np.testing.assert_allclose(result["advected_center"], self.args.center, atol=1e-6)

    def test_cloud_filled_eye_after_microwave_fix(self):
        y, x = np.mgrid[-80:80.5:.5, -80:80.5:.5]
        radius = np.hypot(x, y)
        filled = np.select([radius < 15, radius < 34], [-60., -67.], 18.)
        self.sample.side_effect = [self.sample.return_value, filled]
        self.eye.side_effect = self.fixed_eye
        report = self.run_frame()
        self.assertTrue(report["mw_fix"]["used"])
        self.assertEqual(report["center_source"], "mw_archer")
        self.assertEqual(report["pattern"], "eye")
        self.assertEqual(report["center"], [0., 141.])
        self.assertEqual(report["eye_c"], -60.)
        self.eye.assert_called_once_with(filled, .5)

    def test_small_eye(self):
        self.eye.return_value = dict(pattern="eye", CF=5.)
        self.find.side_effect = [None, (30, 32)]
        report = self.run_frame()
        self.assertTrue(report["mw_fix"]["used"])
        self.assertEqual(report["pattern"], "eye")
        self.assertGreater(report["center"][1], 141.)

    def test_catchup_uses_refined_endpoint(self):
        report = self.run_frame()
        anchor = dict(utc="2026-01-02T00:00Z", center=[0, 139])
        self.args.storm = "test"
        self.args.band, self.args.cache = 13, None
        self.args.trend, self.args.ci_rule, self.args.dry_run = "D", "beven", True
        with (patch.object(rules, "load_history", return_value=(None, [anchor])),
              patch.object(hsd, "required_segments", return_value=[5]),
              patch.object(hsd, "download", return_value=(rules.instant("2026-01-02T06:00Z"), ["B13"]))):
            fills, _ = dt.catchup(self.args, argparse.ArgumentParser(), report)
        self.assertAlmostEqual(fills[0]["center"][1], 140.)
        self.assertNotIn("mw_fix", fills[0])
        self.pps.fetch_overpass.assert_called_once()

    def test_fallback(self):
        for error, reason in [(ValueError("PPS_EMAIL"), "missing_credentials"),
                              (ValueError("无过境"), "no_overpass"),
                              (OSError("private"), "network_or_data_error"),
                              (None, "low_confidence")]:
            self.pps.fetch_overpass.side_effect = error
            self.fix.confidence = "low"
            with redirect_stderr(StringIO()) as stderr:
                report = self.run_frame()
            self.assertEqual(report["center"], self.args.center)
            self.assertEqual(report["mw_fix"], dict(used=False, reason=reason))
            self.assertEqual(len(stderr.getvalue().splitlines()), 1)
            self.assertNotIn("private", stderr.getvalue())

    def test_local_requires_time(self):
        for utc in ("latest", "LOCAL", "2026-01-02"):
            with patch.object(sys, "argv", ["dt", "--mw-fix", "--local", "B13", "--utc", utc,
                                            "--center", "0", "140"]), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    dt.main()
                self.assertEqual(error.exception.code, 2)
