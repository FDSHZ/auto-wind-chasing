import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt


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
        self.enterContext(patch.object(dt.hsd, "read_hsd", return_value=({"band_num": 13}, None)))
        self.sample = self.enterContext(patch.object(dt.hsd, "sample", return_value=np.full((61, 61), -65.)))
        self.enterContext(patch.object(dt, "grid", return_value=(None, None)))
        self.find = self.enterContext(patch.object(dt, "find_eye", return_value=None))
        self.eye = self.enterContext(patch.object(dt, "eye", return_value=dict(pattern="eye", CF=5.)))

    def run_frame(self):
        return dt.measure(self.args, argparse.ArgumentParser())[0]

    def test_eye_first(self):
        self.find.return_value = (30, 30)
        report = self.run_frame()
        self.assertEqual(report["mw_fix"], dict(used=False, reason="infrared_eye"))
        self.pps.fetch_overpass.assert_not_called()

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
            self.assertEqual(info["anchor_utc"], rows[0]["utc"])
            self.assertAlmostEqual(report["center"][1], 141+1/3)
            self.assertEqual(info["dt_hours"], 2.)
            inputs = dict(dt.frame_inputs(report), trend="D")
            dt.rules.record("test", inputs, directory=Path(folder))
            _, saved = dt.rules.load_history("test", directory=Path(folder))
            self.assertEqual(saved[-1]["inputs"]["mw_fix"], info)

    def test_speed_limit_and_reverse_time(self):
        now = dt.rules.instant("2026-01-02T09:00Z")
        rows = [dict(utc="2026-01-02T07:00Z", center=[0, 137])]
        info = dt.advect_fix(self.fix, now, rows)
        self.assertEqual(info["speed_kmh"], 65.)
        x, y = dt.local_xy(*info["advected_center"], *self.fix.center)
        self.assertAlmostEqual(x, -65.)
        self.assertAlmostEqual(y, 0.)

    def test_small_eye(self):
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
        with (patch.object(dt.rules, "load_history", return_value=(None, [anchor])),
              patch.object(dt.hsd, "required_segments", return_value=[5]),
              patch.object(dt.hsd, "download", return_value=(dt.rules.instant("2026-01-02T06:00Z"), ["B13"]))):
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
