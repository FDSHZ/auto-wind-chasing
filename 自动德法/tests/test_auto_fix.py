import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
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
        self.calls.ascat_fix.return_value = dict(used=True, advected_center=[15, 141])
        for ft in (3.1, 3.2, 3.3, 3.4, 3.5):
            with self.subTest(ft=ft):
                self.calls.reset_mock()
                self.rows[:] = [dict(utc="2024-09-05T00:00Z", FT=ft)]
                self.assertEqual(self.measure()["center_source"], "ascat_llcc")
                self.assertEqual(self.order(), ["microwave_fix", "ascat_fix"])

    def test_microwave_short_circuits_vis(self):
        for flags in (dict(ring_detected=True, confidence="medium"),
                      dict(ring_detected=False, confidence="high"),
                      dict(ring_detected=False), dict(confidence="medium"), {}):
            with self.subTest(flags=flags):
                self.calls.microwave_fix.return_value = dict(used=True, advected_center=[15, 141], **flags)
                report = self.measure()
                self.assertEqual(report["vis_fix"], dict(used=False, reason="microwave_fix"))
                self.calls.vis_fix.assert_not_called()

    def test_microwave_eye_short_circuits_vis(self):
        self.find.side_effect = [None, (30, 30)]
        self.calls.microwave_fix.return_value = dict(used=True, advected_center=[15, 141],
                                                    ring_detected=False, confidence="medium")
        report = self.measure()
        self.assertEqual(report["center_source"], "mw_archer")
        self.assertEqual(report["vis_fix"]["reason"], "microwave_fix")
        self.calls.vis_fix.assert_not_called()

    def cross_fix(self, vis, *, dt_hours=1., tilt_km=None, vis_panel=True, missing_ir=False):
        def microwave(args, utc, panel):
            panel.update(pct="mw")
            return dict(used=True, ring_detected=False, confidence="medium", dt_hours=dt_hours,
                        tilt_km=tilt_km, raw_center=[15, 140], advected_center=[15, 140.5])

        def cloud(args, utc, frames, panel):
            if vis_panel:
                panel.update(vectors="vis")
            return vis.copy()

        self.calls.microwave_fix.side_effect = microwave
        self.calls.vis_fix.side_effect = cloud
        fields = [np.full((61, 61), value) for value in (-65., -60., np.nan if missing_ir else -55.)]
        with patch.object(hsd, "sample", side_effect=fields):
            return dt.measure(self.args, argparse.ArgumentParser())

    def test_high_vis_overrides_separated_advected_center(self):
        self.args.storm = "A"
        self.rows.append(dict(utc="2024-09-05T18:00Z", FT=3.5))
        report, field = self.cross_fix(dict(used=True, confidence="high", raw_center=[15, 140]))
        self.assertEqual(self.order(), ["microwave_fix", "vis_fix"])
        self.assertEqual(report["ascat_fix"]["reason"], "microwave_fix")
        self.assertEqual(report["center_source"], "vis_cloud_motion")
        self.assertEqual(report["center"], [15, 140])
        np.testing.assert_array_equal(field, -55.)
        self.assertEqual(report["_panel"], dict(vectors="vis"))
        inputs = dt.frame_inputs(report)
        self.assertTrue(inputs["vis_fix"]["used"])
        self.assertEqual(inputs["vis_fix"]["dt_hours"], 0)
        self.assertEqual(inputs["vis_fix"]["arbitration"], "center_separation")
        self.assertAlmostEqual(inputs["vis_fix"]["separation_km"], 53.7, places=1)
        self.assertFalse(inputs["mw_fix"]["used"])
        self.assertEqual(inputs["mw_fix"]["reason"], "overridden_by_high_confidence_vis")

    def test_high_vis_overrides_time_gap_or_tilt_without_stale_panel(self):
        for hours, tilt, reason in [(-3., None, "overpass_time_gap"), (0., 30., "microwave_tilt")]:
            with self.subTest(reason=reason):
                vis = dict(used=True, confidence="high", raw_center=[15, 140.51])
                report, _ = self.cross_fix(vis, dt_hours=hours, tilt_km=tilt, vis_panel=False)
                self.assertEqual(report["center_source"], "vis_cloud_motion")
                self.assertEqual(report["vis_fix"]["arbitration"], reason)
                self.assertNotIn("_panel", report)

    def test_vis_rejection_keeps_microwave_field_and_panel(self):
        for vis, reason in [
                (dict(used=True, confidence="medium", raw_center=[15, 140]), "requires_high_confidence"),
                (dict(used=True, confidence="low", raw_center=[15, 140]), "requires_high_confidence"),
                (dict(used=False, reason="twilight"), "twilight"),
                (dict(used=False, reason="insufficient_vectors"), "insufficient_vectors"),
                (dict(used=True, confidence="high", raw_center=[15, 140.51]), "insufficient_separation"),
                (dict(used=True, confidence="high", raw_center=[15, 140]), "infrared_unavailable")]:
            with self.subTest(vis=vis):
                report, field = self.cross_fix(vis, missing_ir=reason == "infrared_unavailable")
                self.assertEqual(report["center_source"], "mw_archer")
                self.assertEqual(report["center"], [15, 140.5])
                np.testing.assert_array_equal(field, -60.)
                self.assertEqual(report["_panel"], dict(pct="mw"))
                self.assertTrue(report["mw_fix"]["used"])
                self.assertFalse(report["vis_fix"]["used"])
                self.assertEqual(report["vis_fix"]["reason"], reason)

    def test_unaligned_microwave_kept_without_vis_download(self):
        for stamp in ("00:01", "00:00:01", "00:00:00.000001"):
            with self.subTest(stamp=stamp):
                self.args.utc = f"2024-09-06T{stamp}Z"
                report, _ = self.cross_fix({})
                self.calls.vis_fix.assert_not_called()
                self.assertEqual(report["vis_fix"]["reason"], "unaligned_time")
                self.assertEqual(report["center_source"], "mw_archer")
                self.assertEqual(report["_panel"], dict(pct="mw"))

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

    def test_full_disk_s0101_refresh_and_recenter(self):
        early = rules.instant("2016-07-06T06:00Z")
        full_name = "HS_H08_20160706_0600_B13_FLDK_R20_S0101.DAT.bz2"
        self.args.local = None
        self.args.utc = "2016-07-06T06:00Z"
        self.args.band = 13
        self.args.cache = "cache"
        self.meta.update(total_segments=1, segment_num=1, first_line=1)
        self.calls.microwave_fix.return_value = dict(used=True, advected_center=[16., 141.])
        with patch.object(hsd, "download", return_value=(early, [full_name])), patch.object(
                hsd, "read_hsd", side_effect=[EOFError("corrupt"), (self.meta, None)]), patch.object(
                hsd, "required_segments", side_effect=[[4], [5]]) as req, patch.object(
                hsd, "fetch") as fetch:
            report = self.measure()
        fetch.assert_called_once_with(hsd.segment_url(early, 13, None), "cache", refresh=True)
        self.assertEqual(req.call_count, 1)
        self.assertEqual(report["center_source"], "mw_archer")

    def test_catchup_only_uses_sensors_at_endpoint(self):
        self.args.storm = "A"
        self.args.band = 13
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
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(rules, "RECORDS", Path(folder)))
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
            self.assertIn("--auto-fix", dt.interactive_args("1"))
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
