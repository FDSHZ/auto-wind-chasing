from datetime import datetime, timedelta
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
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
        self.assertEqual((result["ft_source"], result["FT"]), ("慢衰减", 1.))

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


class ContinuousTime(unittest.TestCase):
    def test_offset_six_hour_frames(self):
        history = [dict(utc=at(0), DT=2., dt_clear=True)]
        for minutes in (360, 370, 380, 390, 400, 450, 451):
            with self.subTest(minutes=minutes):
                now = rules.instant(at(minutes/60))
                # The average over the clipped line equals its value at age 3 h.
                expected = 5 - 3 * 180 / minutes if minutes <= 450 else 5
                self.assertAlmostEqual(rules._smooth_dt(history, now, 5.), expected)

    def test_kernel_integrates_intervals(self):
        def measured(hour, value):
            return dict(utc=at(hour), FT=value, DT=value, dt_clear=True)

        sparse = [measured(0, 3), measured(4, 3)]
        dense = sparse[:1] + [measured(i/6, 3) for i in range(1, 25)]
        for history in (sparse, dense):
            data = dict(frame(6, 6, -70), allow_ri=True)
            for pattern in ("shear", "curved_band"):
                result = rules.analyze(history, dict(data, pattern=pattern))
                self.assertAlmostEqual(result["FT_cont"], 3.5)
                self.assertEqual(result["DT"], 6.)
            for flags in (dict(pattern="eye"), dict(manual_dt=6)):
                self.assertEqual(rules.analyze(history, dict(data, **flags))["FT_cont"], 6)
        # Clip the oldest linear segment at the window boundary.
        hist = [measured(0, 2), measured(4, 4), measured(6, 4)]
        result = rules.analyze(hist, dict(frame(8, 4, -65), allow_ri=True))
        self.assertAlmostEqual(result["FT_cont"], 4 - 1/6)

    def test_slow_decay_and_hold(self):
        for cold, expected in [(False, [4.5, 4, 3.5, 3]), (True, [5, 4.5, 4, 3.5])]:
            for step in (1/6, 1, 3, 6):
                history = [row(frame(0, 5, -80))]
                checkpoints = []
                for i in range(1, int(24/step)+1):
                    data = frame(i*step, None, -80 if cold else -35, mg_frac=.95)
                    history.append(rules.analyze(history, data))
                    if i % int(6/step) == 0:
                        checkpoints.append(history[-1]["FT"])
                self.assertEqual(checkpoints, expected)
        self.assertEqual(rules.analyze(history, frame(96, None, 10))["FT"], 1.)

    def test_convergence_and_quantization(self):
        cases = [
            (3, 8, "shear", [3.5, 4, 4.5, 5], [3.5, 4, 4.5, 5]),
            (3, 8, "eye", [4.5, 5.5, 6.25, 7], [4.5, 5.5, 6.2, 7]),
            (7, 1, "shear", [6.25, 5.5, 5, 4.5], [7, 6.5, 6, 5.5]),
        ]
        for initial, signal, pattern, expected, ci in cases:
            for minutes in (10, 60, 180, 360):
                with self.subTest(pattern=pattern, initial=initial, minutes=minutes):
                    history = [dict(utc=at(0), FT=initial)]
                    for minute in range(minutes, 1441, minutes):
                        data = frame(minute/60, signal, -60, pattern)
                        result = rules.analyze(history, data)
                        self.assertEqual(result["FT"], round(round(result["FT_cont"], 10), 1))
                        self.assertEqual(result["CI"] * 10 % 1, 0)
                        history.append(result)
                        if minute % 360 == 0:
                            target = expected[minute//360 - 1]
                            self.assertAlmostEqual(result["FT_cont"], target)
                            self.assertEqual(result["FT"], round(target, 1))
                            self.assertEqual(result["CI"], ci[minute//360 - 1])

    def test_short_pulse_at_different_densities(self):
        # A three-hour pulse contributes 3 T h at every sampling density.
        for minutes in (10, 30, 60):
            hist = []
            for m in range(0, 360, minutes):
                value = 4 if 90 <= m < 270 else 3
                hist.append(dict(utc=at(m/60), FT=3, DT=value, dt_clear=True))
            result = rules.analyze(hist, dict(frame(6, 3, -70), allow_ri=True))
            self.assertAlmostEqual(result["FT_cont"], 3.5)

    def test_archive_preserves_measurement_and_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = frame(0, 3, -77)
            result = rules.record("S1", first, directory=directory)
            self.assertEqual((result["DT"], result["FT"]), (3, 1.5))
            self.assertEqual(result["inputs"]["structure"]["raw_dt"], 3)
            for hour in range(1, 7):
                rules.record("S1", frame(hour, 3, -68), directory=directory)
            before = rules.load_history("S1", directory=directory)[1]
            self.assertAlmostEqual(before[1]["FT_cont"], 1.5 + 1/12)
            self.assertEqual(before[-1]["FT"], 2)
            rules.record("S1", first, directory=directory)
            self.assertEqual(rules.load_history("S1", directory=directory)[1], before)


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

    def test_cli_veto(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rows.json"
            path.write_text(json.dumps([self.eye]), encoding="utf-8")
            argv = ["dt", "--storm", "X", "--center", "15", "120", "--history-file",
                    str(path), "--no-ccc"]
            with (patch.object(sys, "argv", argv), patch.object(plot, "render"),
                  patch.object(dt, "measure", return_value=(self.disk, None)),
                  patch.object(sys, "stdout", StringIO()) as stdout):
                dt.main()
            out = json.loads(stdout.getvalue())
            self.assertEqual((out["ccc"], out["ccc_source"]), (False, "manual"))
            self.assertTrue(out["dt_clear"])
