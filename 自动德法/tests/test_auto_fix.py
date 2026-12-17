import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import ascat_nrt
import center_fix
import dvorak_plot as plot
import dvorak_rules as rules
import hsd_inputs as hsd


class Cascade(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(center=[15., 140.], local=["B13"], utc="2024-09-06T00:00Z",
                                       pattern="auto", no_auto_eye=False, search=45, storm=None,
                                       history_file=None, output=None, auto_fix=True, cache=None)
        self.meta = dict(band_num=13, segment_num=4)
        self.err = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch.object(hsd, "read_hsd", return_value=(self.meta, None)))
        self.enterContext(patch.object(hsd, "required_segments", return_value=[4]))
        self.enterContext(patch.object(hsd, "sample", return_value=np.full((61, 61), -65.)))
        self.enterContext(patch.object(hsd, "grid", return_value=(None, None)))
        self.find = self.enterContext(patch.object(dt, "find_eye", return_value=None))
        self.enterContext(patch.object(dt, "eye", return_value=dict(pattern="eye", CF=5.)))
        self.rows = []
        self.enterContext(patch.object(rules, "load_history", return_value=(None, self.rows)))
        self.calls = Mock()
        for name in ("ascat_fix", "microwave_fix", "vis_fix"):
            sensor = self.enterContext(patch.object(center_fix, name, return_value=dict(used=False, reason="miss")))
            self.calls.attach_mock(sensor, name)

    def measure(self):
        return dt.measure(self.args, argparse.ArgumentParser())[0]

    def order(self):
        return [call[0] for call in self.calls.mock_calls]

    def test_eye_short_circuit(self):
        self.find.return_value = (30, 30)
        self.assertEqual(self.measure()["center_source"], "ir_eye")
        self.assertEqual(self.order(), [])

    def test_weak_ascat_first(self):
        self.args.history_file = "history"
        self.rows.extend([dict(utc="2024-09-05T20:00Z", FT=3.),
                          dict(utc="2024-09-05T16:00Z", FT=5.),
                          dict(utc=self.args.utc, FT=5.)])
        self.args.seed = [4.5]
        self.calls.microwave_fix.return_value = dict(used=True, advected_center=[15, 141])
        self.assertEqual(self.measure()["center_source"], "mw_archer")
        self.assertEqual(self.order(), ["ascat_fix", "microwave_fix"])
        self.assertEqual(self.err.getvalue(), "")

    def test_borderline_microwave_then_ascat(self):
        self.args.storm = "A"
        self.rows.append(dict(utc="2024-09-05T00:00Z", FT=3.5))
        self.calls.ascat_fix.return_value = dict(used=True, advected_center=[15, 141])
        self.assertEqual(self.measure()["center_source"], "ascat_llcc")
        self.assertEqual(self.order(), ["microwave_fix", "ascat_fix"])

    def test_strong_history_or_seed(self):
        self.args.storm = "A"
        self.calls.microwave_fix.return_value = dict(used=True, advected_center=[15, 141])
        for utc, seed in [("2024-09-05T18:00Z", None), ("2024-09-04T23:59Z", [4.5]),
                          ("2024-09-04T23:59Z", [3., 4.5])]:
            self.calls.reset_mock()
            self.rows[:] = [dict(utc=utc, FT=4.)]
            self.args.seed = seed
            report = self.measure()
            self.assertEqual(report["ascat_fix"]["reason"], "storm_too_strong")
            self.assertEqual(report["center_source"], "mw_archer")
            self.assertEqual(self.order(), ["microwave_fix"])

    def test_vis_pinhole(self):
        self.find.side_effect = [None, (30, 31)]
        self.calls.vis_fix.return_value = dict(used=True, raw_center=[15, 141])
        report = self.measure()
        self.assertEqual(self.order(), ["ascat_fix", "microwave_fix", "vis_fix"])
        self.assertEqual(self.find.call_args.args[2], 15)
        self.assertEqual(report["pattern"], "eye")
        self.assertEqual(dt.frame_inputs(report)["center_source"], "vis_cloud_motion")
        self.assertEqual(self.err.getvalue(), "")

    def test_all_miss(self):
        report = self.measure()
        self.assertEqual(report["center_source"], "initial_guess")
        self.assertEqual(report["center"], self.args.center)
        self.assertEqual(len(self.err.getvalue().splitlines()), 1)

    def test_failed_supplement_continues(self):
        self.calls.ascat_fix.return_value = dict(used=True, advected_center=[15, 141])
        self.calls.microwave_fix.return_value = dict(used=True, advected_center=[15, 142])
        with patch.object(hsd, "required_segments", side_effect=[[3, 4], [4]]), patch.object(
                hsd, "fetch", side_effect=TimeoutError()):
            report = self.measure()
        self.assertEqual(report["ascat_fix"]["reason"], "infrared_unavailable")
        self.assertEqual(report["center_source"], "mw_archer")
        self.assertEqual(self.err.getvalue(), "")

    def test_catchup_only_uses_sensors_at_endpoint(self):
        self.args.storm = "A"
        self.args.band = 13
        self.args.trend = "S"
        self.args.ci_rule = "beven"
        self.args.dry_run = True
        self.args.local = None
        self.rows.append(dict(utc="2024-09-05T06:00Z", center=[15, 139], FT=3.))
        self.calls.ascat_fix.return_value = dict(used=True, advected_center=[15, 141])

        def download(utc, *args):
            return rules.instant(utc), ["B13"]

        with patch.object(hsd, "download", side_effect=download):
            current = self.measure()
            fills, _ = dt.catchup(self.args, argparse.ArgumentParser(), current)
        self.assertEqual(self.order(), ["ascat_fix"])
        self.assertEqual([f["center_source"] for f in fills], ["initial_guess"] * 2)

    def cli(self, *flags):
        with patch.object(sys, "argv", ["dt", *flags]), patch.object(plot, "render"), redirect_stdout(StringIO()) as out:
            dt.main()
            return json.loads(out.getvalue())

    def test_local_without_time_or_other_ir(self):
        for utc, band in [("latest", 13), ("2024-09-06", 13), (self.args.utc, 7)]:
            self.meta["band_num"] = band
            report = self.cli("--local", "file", "--center", "15", "140", "--utc", utc, "--auto-fix")
            self.assertEqual(report["center_source"], "initial_guess")
        self.assertEqual(self.order(), [])

    def test_opt_out_and_bare_cli(self):
        for flags in [[], ["--no-auto-fix", "--auto-fix", "--mw-fix", "--vis-fix", "--ascat-fix"]]:
            report = self.cli("--local", "file", "--utc", self.args.utc, "--center", "15", "140",
                              "--no-auto-eye", *flags)
            self.assertEqual(report["center_source"], "initial_guess")
        self.find.assert_not_called()
        self.assertEqual(self.order(), [])

    def test_interactive_defaults(self):
        live = dict(status="ok", storms=[dict(source="JMA", id="01", name="A",
                                              utc=self.args.utc, center=self.args.center)])
        for entry, answers in [("1", ["1", "", "l"]), ("2", [self.args.utc+" 15 140", ""]),
                               ("file.DAT", ["15 140", "A", ""])]:
            with patch.object(hsd, "active_storms", return_value=live), redirect_stdout(StringIO()), patch(
                    "builtins.input", side_effect=answers):
                self.assertIn("--auto-fix", dt.interactive_args(entry))
        with (patch.object(hsd, "active_storms", return_value=live), redirect_stdout(StringIO()),
              patch.object(rules, "load_history", return_value=(None, [])),
              patch("builtins.input", side_effect=["1", "", ""])):
            self.assertNotIn("--auto-fix", dt.interactive_args("1"))
        with patch("builtins.input", side_effect=[self.args.utc+" 15 140", ""]):
            self.cli("--interactive", "file.DAT", "--no-auto-fix")
        self.assertEqual(self.order(), [])


class Physics(unittest.TestCase):
    def test_twilight_normalization(self):
        args = argparse.Namespace(center=[15, 140], cache=None)
        field = np.ones((7, 7))
        with patch.object(hsd, "grid", return_value=(field, field)), patch.object(
                hsd, "required_segments", return_value=[4]), patch.object(
                hsd, "fetch_many", side_effect=lambda urls, *a, **kw: urls), patch.object(
                hsd, "read_hsd"), patch.object(hsd, "sample", return_value=field), patch.object(
                center_fix, "solar_zenith", side_effect=[84, 80, 77]) as sun:
            images = center_fix.cloud_frames(args, "2024-09-06T00:00Z", [], True)
        self.assertEqual([rules.instant(c.args[0]).minute for c in sun.call_args_list], [40, 50, 0])
        np.testing.assert_allclose([im[3, 3] for im in images],
                                   1/np.maximum(.15, np.cos(np.radians([84, 80, 77]))))

    def test_guard_with_recent_ft_and_seed_short_circuit(self):
        args = argparse.Namespace(center=[15, 140], search=45, ascat_hours=5, seed=[4.5])
        utc = "2024-09-06T00:00Z"
        now = rules.instant(utc)
        a = ascat_nrt
        scene = dict(when=now, strong=True, summary={})
        with patch.object(a, "credentials", return_value=(Mock(), Mock())), patch.object(
                a, "authorize") as auth, patch.object(a, "candidates", return_value=[("metopb", (now,)*3)]), patch.object(
                a, "download"), patch.object(a, "read_nc"), patch.object(a, "analyze", return_value=scene):
            self.assertEqual(center_fix.ascat_fix(args, utc, [])["reason"], "storm_too_strong")
            auth.assert_not_called()
            rows = [dict(utc="2024-09-05T18:00Z", FT=3.5)]
            with patch.object(center_fix, "prior_ft", wraps=center_fix.prior_ft) as check:
                _, ft, rejection = center_fix.ascat_guard(args, now, rows)
                self.assertEqual((ft, rejection), (3.5, None))
                self.assertEqual(center_fix.ascat_fix(args, utc, rows, checked=True)["reason"],
                                 "storm_too_strong")
                self.assertEqual(check.call_count, 1)
            auth.assert_called_once()
