from datetime import datetime, timedelta
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import dvorak_plot as plot
import dvorak_rules as rules


def at(hour):
    return (datetime(2024, 9, 13) + timedelta(hours=hour)).isoformat() + "Z"


def frame(hour, raw, temp, pattern="shear", **features):
    return dict(utc=at(hour), center=[15, 120], pattern=pattern, CF=raw,
                structure=dict(pattern=pattern, raw_dt=raw, core_p10_c=temp, **features))


def row(data):
    return dict(utc=data["utc"], FT=data["CF"], inputs=data)


class Structure(unittest.TestCase):
    def test_clear_core_and_dissipation(self):
        current = frame(24, None, 15)
        current["structure"] = dt.structure(np.full((301, 301), 15.), 1, current)
        features = current["structure"]
        self.assertEqual(features["symmetry"], 0.)
        self.assertIsNone(features["raw_dt"])
        prior = row(frame(0, 2., 15, mg_frac=.01))
        result = rules.analyze([prior], current)
        self.assertEqual((result["trend"], result["trend_source"]), ("W", "auto"))
        for raw, mg, expected in [(None, .2, "W"), (1.5, .19, "S"), (None, 0., "S")]:
            base = dict(raw_dt=raw, mg_frac=mg)
            self.assertEqual(rules.auto_trend(features, [(24, base, {})]), expected)
        for changes in (dict(mg_frac=.05), dict(dg_frac=.1), dict(raw_dt=2.)):
            self.assertEqual(rules.auto_trend(dict(features, **changes),
                                              [(24, prior["inputs"]["structure"], prior)]), "S")

    def test_flat_anvil_and_small_spiral(self):
        y, x = np.mgrid[150:-150.5:-.5, -150:150.5:.5]
        angle = np.arctan2(y, x) % (2*np.pi)
        r = np.hypot(x, y)
        for size, width, extent, scale, minimum in [(105, 6, 4.7, 1.65, .70),
                                                    (12, 1.5, 2.3, 1.12, .30)]:
            axis = size*np.exp(-np.tan(np.radians(10))*angle)
            mask = (angle < extent) & (r >= axis-width) & (r < axis*scale)
            result = dt.curved_band(np.where(mask, -58., 15.), .5, 15)
            self.assertGreaterEqual(result["wraps"], minimum)

    def test_shifted_focus_does_not_widen_one_sided_arc(self):
        y, x = np.mgrid[100:-100.5:-.5, -100:100.5:.5]
        angle = (np.arctan2(y, x-16)+.7) % (2*np.pi)
        axis = 20*np.exp(-np.tan(np.radians(10))*angle)
        mask = (angle < 1.4) & (abs(np.hypot(x-16, y)-axis) < 2)
        self.assertIsNone(dt.curved_band(np.where(mask, -60., 15.), .5, 15)["CF"])

    def test_ccc_across_transition(self):
        current = dict(pattern="embc", cdo_radius_nmi=80, cdo_ratio=.9, symmetry=.95,
                       mg_frac=.99, cdo_flatness=3, auto_bf=0)
        transition = (3, dict(cdo_radius_nmi=78), {})
        for old, previous in [({"has_eye": True}, {}), ({"cdo_radius_nmi": 40}, {}),
                              ({}, {"ccc": True})]:
            self.assertTrue(rules.auto_ccc(current, [(6, old, previous), transition]))
            self.assertFalse(rules.auto_ccc(current, [(19, old, previous), transition]))

    def test_wide_anvil_and_shear(self):
        y, x = np.mgrid[180:-180.5:-.5, -180:180.5:.5]
        angle = (np.arctan2(y, x)-np.radians(310)) % (2*np.pi)
        axis = 105*np.exp(-np.tan(np.radians(10))*angle)
        r = np.hypot(x, y)
        anvil = (angle < 1.5*np.pi) & (r >= axis-6) & (r < 1.65*axis)
        t = np.where(anvil, np.where(abs(r-axis) <= 6, -73., -55.), 15.)
        band = dt.classify(t, .5, 15)
        self.assertEqual((band["pattern"], band["cold_bonus"]), ("curved_band", .5))
        self.assertAlmostEqual(band["wraps"], .75, delta=.05)
        shield = np.where(x > 18 + .002*y*y, np.maximum(-75., -42.-x/2), 15.)
        self.assertEqual(dt.classify(shield, .5, 15)["pattern"], "shear")

    def test_trends_and_lag(self):
        history = [row(frame(0, 4, -55))]
        for hour, raw, temp in [(6, 5, -65), (12, 6, -72)]:
            result = rules.analyze(history, frame(hour, raw, temp, "eye"))
            self.assertEqual((result["trend"], result["trend_source"]), ("D", "auto"))
            self.assertIn("自动趋势 D", result["triggers"])
            history.append(result)
        pause = rules.analyze(history, frame(18, 4, -50))
        self.assertEqual(pause["trend"], "S")
        collapse = rules.analyze(history[1:], frame(18, 4, -50))
        self.assertEqual(collapse["trend"], "W")
        self.assertGreater(collapse["CI"], collapse["FT"])
        steady = rules.analyze(history[:1], frame(24, 4, -65))
        self.assertIn("自动趋势 S", steady["triggers"])

    def test_reversals_and_interpolation(self):
        for early, peak, now in [(4, 6, 4.5), (6, 4, 5.5)]:
            history = [row(frame(0, early, -60)), row(frame(12, peak, -12*peak))]
            self.assertEqual(rules.analyze(history, frame(24, now, -60))["trend"], "S")
        history = [row(frame(0, 3, -60)), row(frame(12, 5, -60))]
        self.assertEqual(rules.analyze(history, frame(30, 4, -60))["trend"], "S")

    def test_weakening_while_ft_catches_up(self):
        history = [dict(row(frame(hour, raw, -50)), FT=ft)
                   for hour, raw, ft in [(0, 7.5, 7.5), (12, 2., 6.5), (24, 1.5, 5.5)]]
        for hour, raw, met, ft in [(30, 2.5, 6., 5.), (36, 3., 5., 4.),
                                   (42, 2.5, 4.5, 3.5), (48, 3., 4., 3.)]:
            data = frame(hour, raw, -50)
            if hour == 36:
                manual = rules.analyze(history, dict(data, trend="D"))
                self.assertEqual((manual["trend_source"], manual["trend"], manual["MET"]),
                                 ("manual", "D", 7.5))
                self.assertNotIn("自动趋势 W", manual["triggers"])
            result = rules.analyze(history, data)
            self.assertEqual((result["trend_source"], result["trend"]), ("auto", "W"))
            self.assertEqual([t for t in result["triggers"] if t.startswith("自动趋势")],
                             ["自动趋势 W"])
            self.assertEqual((result["DT"], result["MET"], result["FT"]), (raw, met, ft))
            history.append(result)

    def test_rebound_while_ft_still_lags(self):
        history = [dict(row(frame(0, 2., -50)), FT=4.5)]
        for raw, manual, trend, met in [(3.5, None, "S", 4.5), (4., None, "D", 5.5),
                                        (3.5, "D", "D", 5.5)]:
            with self.subTest(raw=raw, manual=manual):
                data = dict(frame(24, raw, -50), trend=manual)
                result = rules.analyze(history, data)
                self.assertEqual((result["trend"], result["MET"]), (trend, met))
                self.assertEqual(result["trend_source"], "manual" if manual else "auto")
                self.assertEqual([t for t in result["triggers"] if t.startswith("自动趋势")],
                                 [] if manual else ["自动趋势 " + trend])

    def test_weakening_needs_clear_objective_dt(self):
        history = [dict(row(frame(0, 2., -50)), FT=4.5)]
        data = frame(24, 3., -50)
        self.assertEqual(rules.analyze(history, data)["trend"], "W")
        for flags in (dict(ccc=True), dict(unclear_dt=True), dict(manual_dt=2.),
                      dict(CF=None), dict(CF=4.)):
            with self.subTest(flags=flags):
                self.assertEqual(rules.analyze(history, dict(data, **flags))["trend"], "D")
        result = rules.analyze([dict(utc=at(0), FT=4.5)], data)
        self.assertEqual((result["trend_source"], result["trend"], result["MET"]),
                         ("auto", "W", 3.5))

    def test_weakening_uses_dt_including_band(self):
        data = dict(frame(24, 4., -50, "eye"), auto_bf=1.)
        for old, expected in [(6., ("S", 6.)), (6.5, ("W", 5.))]:
            history = [dict(row(frame(0, 4., -50, "eye")), FT=old)]
            result = rules.analyze(history, dict(data, rate="rapid"))
            self.assertEqual((result["trend"], result["MET"]), expected)
            self.assertEqual((result["BF"], result["DT"]), (1., 5.))
            self.assertLessEqual(result["DT"], result["MET"])
            self.assertEqual(result["triggers"].count("自动外带 BF +1.0"), 1)

    def test_no_ft_comparison(self):
        for ft, expected in [(1, "D"), (4.5, "S")]:
            history = [dict(utc=at(0), FT=ft)]
            result = rules.analyze(history, frame(6, 6, -75))
            self.assertEqual((result["trend"], result["trend_source"]), (expected, "default"))
        history = [row(frame(0, 6, -75))]
        self.assertEqual(rules.analyze(history, dict(utc=at(6), CF=3))["trend_source"], "default")

    def test_measured_catchup(self):
        anchor = dict(row(frame(0, 4, -55)), center=[15, 120], trend="W")
        args = SimpleNamespace(storm="X", history_file=None, trend=None, band=13,
                               cache=None, ci_rule="beven", dry_run=True)
        with (patch.object(rules, "load_history", return_value=(None, [anchor])),
              patch.object(dt, "measure", return_value=(frame(6, 5, -65), None))):
            fills, _ = dt.catchup(args, None, frame(12, 6, -72))
        self.assertIsNone(fills[0]["trend"])
        self.assertEqual(rules.analyze([anchor], fills[0])["trend"], "D")

    def test_first_assessment_cap_aligns_trend_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = frame(0, 3.0, -77, mg_frac=.67, dg_frac=.78, symmetry=.55)
            first["auto_patterns"] = dict(fallback=dict(pattern="shear", CF=3.0))
            r0 = rules.record("S1", first, directory=directory)
            self.assertEqual((r0["CF"], r0["DT"], r0["FT"]), (3.0, 3.0, 1.5))
            self.assertEqual(r0["inputs"]["structure"]["raw_dt"], 1.5)

            r6 = rules.record("S1", frame(6, 2.0, -68, mg_frac=.42, dg_frac=.58, symmetry=.55), directory=directory)
            self.assertNotEqual(r6["trend"], "W")
            self.assertEqual(r6["FT"], 2.0)

            rules.record("S1", frame(12, 2.5, -69, mg_frac=.45, dg_frac=.60, symmetry=.60), directory=directory)
            rules.record("S1", frame(18, 2.5, -70, mg_frac=.40, dg_frac=.56, symmetry=.60), directory=directory)
            r24 = rules.record("S1", frame(24, 3.0, -68, mg_frac=.30, dg_frac=.48, symmetry=.62), directory=directory)
            self.assertNotEqual(r24["trend"], "W")
            self.assertEqual(r24["FT"], 3.0)

            # Replaying the storm archive from frame 0 is idempotent.
            replay_r0 = rules.record("S1", first, directory=directory)
            self.assertEqual((replay_r0["FT"], replay_r0["inputs"]["structure"]["raw_dt"]), (1.5, 1.5))
            _, rows = rules.load_history("S1", directory=directory)
            self.assertEqual([r["FT"] for r in rows], [1.5, 2.0, 2.5, 2.5, 3.0])

            # Genuine convective collapse at +24h still triggers weakening trend W.
            collapsed = rules.analyze(rows[:4], frame(24, 1.0, -35, mg_frac=.02, dg_frac=.08, symmetry=.10))
            self.assertEqual((collapsed["trend"], collapsed["trend_source"]), ("W", "auto"))


class CloudCover(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-150:151, -150:151]
        field = np.where(np.hypot(x, y) <= 88, -69., 10.)
        self.disk = dt.classify(field, 1, 15, allow_embc=True)
        self.disk.update(utc=at(6), center=[15, 120], png="mock.png",
                         structure=dt.structure(field, 1, self.disk))
        self.eye = row(frame(0, 6, -72, "eye", cdo_radius_nmi=0))

    def test_entry_hold_and_exit(self):
        data = dt.frame_inputs(self.disk)
        json.dumps(data["structure"], allow_nan=False)
        self.assertTrue(all(np.isscalar(v) for v in data["structure"].values()))
        self.assertFalse(rules.analyze([], data)["ccc"])
        self.assertFalse(rules.analyze([self.eye], dict(data, utc=at(19)))["ccc"])
        history = [self.eye]
        for hour in (6, 12):
            cover = rules.analyze(history, dict(data, utc=at(hour)))
            self.assertEqual((cover["ccc_source"], cover["FT"], cover["DT"]), ("auto", 6, None))
            self.assertIn("自动识别 CCC", cover["triggers"])
            history.append(cover)
        recovered = rules.analyze(history, frame(18, 6, -72, "eye"))
        self.assertFalse(recovered["ccc"])
        self.assertIsNone(recovered["ccc_source"])
        for changes in (dict(wraps=.65), dict(auto_bf=.5), dict(cdo_flatness=9),
                        dict(cdo_ratio=.6), dict(symmetry=.6)):
            current = dict(data, utc=at(18), structure=dict(data["structure"], **changes))
            self.assertFalse(rules.analyze(history, current)["ccc"])

    def test_growth_required_for_featureless_history(self):
        data = dt.frame_inputs(self.disk)
        self.assertFalse(rules.analyze([row(dict(data, utc=at(0)))], data)["ccc"])
        prior = row(frame(0, 4, -65, "curved_band", wraps=.75, cdo_radius_nmi=85))
        self.assertFalse(rules.analyze([prior], data)["ccc"])
        prior["inputs"]["structure"]["cdo_radius_nmi"] = 70
        self.assertTrue(rules.analyze([prior], data)["ccc"])
        prior = row(frame(0, 4, -60, cdo_radius_nmi=35))
        self.assertTrue(rules.analyze([prior], data)["ccc"])
        self.assertTrue(rules.analyze([], dict(data, ccc=True))["ccc"])

    def test_cli_veto_and_manual_trend(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rows.json"
            path.write_text(json.dumps([self.eye]), encoding="utf-8")
            argv = ["dt", "--storm", "X", "--center", "15", "120", "--history-file",
                    str(path), "--no-ccc", "--trend", "D"]
            with (patch.object(sys, "argv", argv), patch.object(plot, "render"),
                  patch.object(dt, "measure", return_value=(self.disk, None)),
                  patch.object(sys, "stdout", StringIO()) as stdout):
                dt.main()
            out = json.loads(stdout.getvalue())
            self.assertEqual((out["ccc"], out["ccc_source"]), (False, "manual"))
            self.assertEqual((out["trend"], out["trend_source"]), ("D", "manual"))
