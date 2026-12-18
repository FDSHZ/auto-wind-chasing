import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import dvorak_plot as plot
import hsd_inputs as hsd
import dvorak_rules as rules


Y, X = np.mgrid[150:-150.5:-.5, -150:150.5:.5]
R = np.hypot(X, Y)
AZ = np.degrees(np.arctan2(Y, X)) % 360
UTC = "2026-06-02T00:00Z"


def spiral(wraps, sign=1, temp=-55., gap=0):
    angle = ((AZ-310)*sign) % 360
    radius = 115*np.exp(-np.tan(np.radians(10))*np.radians(angle))
    band = (angle < wraps*360) & (abs(R-radius) <= 6)
    if gap:
        band &= abs(angle-160) > gap/2
    return np.where(band, temp, 18.)


def rainband(degrees, temp=-48., gap=20):
    outer = (R >= 40+gap) & (R < 52+gap) & ((AZ+40) % 360 < degrees)
    return np.select([R < 40, outer], [-45., temp], 18.)


class Patterns(unittest.TestCase):
    def test_band_anchors_and_fifths(self):
        self.assertIsNone(dt.band_number(.1999))
        self.assertEqual(dt.band_number(.20), 1.)
        anchors = (.225, .275, .34, .48, .68, .905, 1.18, 1.33)
        for i, (left, right) in enumerate(zip(anchors, anchors[1:])):
            self.assertEqual([dt.band_number(w) for w in np.linspace(left, right, 6)],
                             [(10 + 5*i + j)/10 for j in range(6)])
        self.assertEqual(dt.band_number(2.), 4.5)

    def test_shear_distance_anchors(self):
        # Half-pixel edge distances are exact multiples of 1 nmi at step 2.
        field = np.full((201, 201), 15.)
        for d, expected in [(-31, 3.5), (-21, 3.3), (-11, 3.), (5, 3.), (9, 3.), (29, 2.8), (31, 2.7),
                            (39, 2.5), (45, 2.5), (57, 2.1), (75, 1.), (81, 1.), (91, None)]:
            field.fill(15.)
            field[:, 100+(d+1)//2:] = -65.
            self.assertEqual(dt.shear(field, 2)["CF"], expected, d)
        field.fill(-30.5)
        field[80:120, 80:120] = -42.
        field[92:109, 99:104] = -75.  # 340 nmi², below the LG minimum
        self.assertEqual(dt.shear(field, 2)["CF"], 2.5)

    def test_shear_symmetric_ramps_and_plateau(self):
        field = np.full((101, 101), -60.)
        for center, midpoint in [(-20, 3.25), (30, 2.75)]:
            for offset in (0, 2, 6, 10):
                pair = []
                for d in (center-offset, center+offset):
                    with patch.object(dt, "_shear_clouds", return_value=[(d, 350, -60., {})]):
                        pair.append(dt.shear(field, 1)["CF"])
                self.assertEqual(pair, [round(midpoint+offset/40, 1), round(midpoint-offset/40, 1)])
                if offset:
                    self.assertEqual(sum(pair), 2*midpoint)
        for d in (-10, -5, 0, 5, 10, 15, 20):
            with patch.object(dt, "_shear_clouds", return_value=[(d, 350, -60., {})]):
                self.assertEqual(dt.shear(field, 1)["CF"], 3.)

    def test_shear_weak_anvil_and_midpoint(self):
        field = np.full((201, 201), 15.)
        for d, expected in [(45, 2.5), (47, 1.), (57, 1.), (75, 1.)]:
            field.fill(15.)
            field[:, 100+(d+1)//2:] = -47.99
            self.assertEqual(dt.shear(field, 2)["CF"], expected, d)
        # Near edge at 7.5 x 8 = 60 nmi. Removing one row drops 3200 to 2880 nmi².
        for peak, expected in [(-41.5, 1.), (-44.1, 1.), (-48., 1.5), (-54.2, 1.7), (-63.5, 2.)]:
            field.fill(15.)
            field[95:105, 108:113] = peak
            self.assertEqual(dt.shear(field, 8)["CF"], expected, peak)
        field[95] = 15.
        self.assertEqual(dt.shear(field, 8)["CF"], 1.5)

    def test_bf_arc_anchors_and_best_window(self):
        for temp, minimum in [(-48., 165), (-58., 120)]:
            field = rainband(180, temp)
            for arc, expected in [(89, 0.), (90, .5), ((90+minimum)/2, .5),
                                  (90+(minimum-90)*.6, .6), (minimum, 1.), (180, 1.)]:
                with patch.object(dt, "longest_arc", side_effect=lambda mask, **kw: (0, arc if mask.any() else 0)):
                    self.assertEqual(dt.auto_bf(field, .5), expected)
        arcs = iter([150, 90])
        with patch.object(dt, "longest_arc", side_effect=lambda *a, **kw: (0, next(arcs, 0))):
            self.assertEqual(dt.auto_bf(field, .5), .8)

    def test_cirrus_covered_slot(self):
        for slot, cut in ((18., -30.5), (-36., -41.5), (-46., -53.5)):
            with self.subTest(slot=slot):
                field = np.minimum(spiral(.65, temp=-72.), slot)
                result = dt.curved_band(field, .5, 15)
                self.assertEqual(result["band_cut"], cut)
                self.assertAlmostEqual(result["wraps"], .65, delta=.06)
                disk = np.where(np.hypot(X-55, Y) <= 45, -72., slot)
                self.assertIsNone(dt.curved_band(disk, .5, 15)["CF"])
                edge = 40 + .004*Y**2
                bow = np.where((X > edge) & (X < edge+20), -72., slot)
                self.assertIsNone(dt.curved_band(bow, .5, 15)["CF"])

    def test_irregular_inner_edge_under_cirrus(self):
        angle = np.radians((AZ-310) % 360)
        axis = 60*np.exp(-np.tan(np.radians(10))*angle) + 5*np.sin(8*angle)
        field = np.where((angle < 4) & (abs(R-axis) < 5), -72., -46.)
        result = dt.curved_band(field, .5, 15)
        self.assertAlmostEqual(result["wraps"], 4/(2*np.pi), delta=.04)

    def test_cold_slot_outer_flank(self):
        polar = np.array([[-46., -65., -65., -46.],
                          [-46., -65., -65., np.nan],
                          [-46., -65., -62., np.nan],
                          [-46., -62., -59., np.nan]])
        az, _, _, ridge = dt.band_edges(polar, 1, -53.5)
        np.testing.assert_array_equal(az, [0, 2])
        np.testing.assert_array_equal(ridge, [-65., -65.])

    def test_slot_entry_and_core_threshold(self):
        field = np.minimum(spiral(.65, temp=-68.), -46.)
        field[R < 2] = -56.
        result = dt.curved_band(field, .5, 15)
        self.assertAlmostEqual(result["wraps"], .65, delta=.06)
        self.assertGreater(np.hypot(*result["focus_offset_nmi"]), 0)
        field[R < 2] = -68.
        self.assertIsNone(dt.curved_band(field, .5, 15)["CF"])
        weak = np.minimum(spiral(.65, temp=-60.), -46.)
        weak[0, 0] = -72.
        self.assertIsNone(dt.curved_band(weak, .5, 15)["CF"])

    def test_radial_runs_keep_their_own_ridges(self):
        polar = np.array([[18, -45, -45, 18, -72, -72, 18],
                          [18, -72, -72, np.nan, 18, 18, 18],
                          [18, -72, -65, np.nan, 18, 18, 18],
                          [18, -65, -65, -65, -65, -65, -65]])
        az, inner, _, ridge = dt.band_edges(polar, 1)
        np.testing.assert_array_equal(az, [0, 0, 2])
        np.testing.assert_array_equal(inner, [.5, 3.5, .5])
        np.testing.assert_array_equal(ridge, [-45, -72, -72])

    def test_isolated_bubble_near_center(self):
        for distance in (18, 22, 25):
            with self.subTest(distance=distance):
                field = np.where(np.hypot(X-distance, Y) <= 15, -72., 18.)
                self.assertIsNone(dt.curved_band(field, .5, 15)["CF"])
                self.assertEqual(dt.classify(field, .5, 15)["pattern"], "shear")

    def test_small_mg_pit_inside_cdo_rejected(self):
        for a, b, dx, dy in ((7, 7, 0, 0), (9, 9, 0, 0), (11, 8, 0, 0), (10, 7, 2, -1)):
            with self.subTest(a=a, b=b, dx=dx, dy=dy):
                pit = ((X-dx)/a)**2 + ((Y-dy)/b)**2 < 1
                field = np.where(pit, -46., np.where(R < 55, -70., 18.))
                self.assertIsNone(dt.curved_band(field, .5, 15)["CF"])

    def test_convex_back_and_missing_outer_flank(self):
        y, x = Y[::2, ::2], X[::2, ::2]
        for width in (20, 60):
            edge = 40 + .004*y*y
            bow = np.where((x > edge) & (x < edge+width), -65., 18.)
            self.assertEqual(dt.classify(bow, 1, 15)["pattern"], "shear")
        cropped = np.where(x > 85, -65., 18.)
        self.assertIsNone(dt.curved_band(cropped, 1, 15)["CF"])
        clipped = spiral(.65, temp=-72)
        angle = (AZ-310) % 360
        clipped[R > 115*np.exp(-np.tan(np.radians(10))*np.radians(angle))+6] = np.nan
        self.assertIsNone(dt.curved_band(clipped, .5, 15)["CF"])

    def test_spirals_and_runtime(self):
        for lat in (15, -15):
            for wraps, temp, cf in ((.45, -55, 2.5), (.65, -55, 3.), (.90, -72, 4.)):
                with self.subTest(lat=lat, wraps=wraps):
                    t = spiral(wraps, np.sign(lat), temp)
                    start = perf_counter()
                    self.assertIsNone(dt.find_eye(t, .5))
                    result = dt.classify(t, .5, lat)
                    elapsed = perf_counter()-start
                    self.assertEqual((result["pattern"], result["CF"]), ("curved_band", cf))
                    self.assertAlmostEqual(result["wraps"], wraps, delta=.06)
                    self.assertEqual(result["cold_bonus"], .5 if temp == -72 else 0.)
                    self.assertLess(elapsed, .08)

    def test_equator_and_warm_break(self):
        self.assertEqual(dt.curved_band(spiral(.9, -1), .5, 1)["rotation"], "CW")
        self.assertLess(dt.curved_band(spiral(.9, gap=30), .5, 15)["wraps"], .58)
        self.assertGreater(dt.curved_band(spiral(.9, gap=8), .5, 15)["wraps"], .78)

    def test_offset_multiple_turns(self):
        r = np.hypot(X-12, Y+12)
        angle = np.arctan2(Y+12, X-12) % (2*np.pi)
        mask = np.zeros_like(r, dtype=bool)
        for theta in (angle, angle+2*np.pi):
            radius = 115*np.exp(-np.tan(np.radians(10))*theta)
            mask |= (theta < 1.42*2*np.pi) & (abs(r-radius) < 5)
        result = dt.curved_band(np.where(mask, -72., 18.), .5, 20)
        self.assertEqual(result["CF"], 5.)
        self.assertAlmostEqual(result["wraps"], 1.42, delta=.06)
        self.assertLessEqual(np.hypot(*result["focus_offset_nmi"]), 25)
        ruler = result["ruler"]
        x, y = ruler["focus_offset_nmi"]
        theta = plot.SPIRAL_STEP*np.arange(ruler["start_idx"], ruler["end_idx"]+1)
        radius = ruler["outer_nmi"]*np.exp(-plot.SPIRAL_PITCH*theta)
        self.assertGreater(radius.min(), np.hypot(x, y)+5)
        angle = theta+np.radians(ruler["phase_deg"])
        az = np.unwrap(np.arctan2(y+radius*np.sin(angle), x+radius*np.cos(angle)))
        self.assertTrue((np.diff(az) > 0).all())
        self.assertGreaterEqual(np.ptp(az), .8*np.ptp(theta))

    def test_eye_and_outer_band(self):
        t = rainband(180)
        t[R < 40] = -65.
        t[R < 10] = 15.
        start = perf_counter()
        center = dt.find_eye(t, .5)
        self.assertIsNotNone(center)
        result = dt.classify(t, .5, 15, detected_eye=dt.eye(t, .5, center))
        self.assertLess(perf_counter()-start, .05)
        self.assertEqual((result["pattern"], result["auto_bf"]), ("eye", 1.))

    def test_signed_shear_and_solid_mass(self):
        for d, cf in ((55, 2.), (36, 2.6), (10, 3.), (-25, 3.4)):
            field = np.where(np.hypot(X-45-d, Y) <= 45, -57., 20.)
            result = dt.classify(field, .5, 12, allow_embc=False)
            self.assertEqual((result["pattern"], result["CF"]), ("shear", cf))
            self.assertAlmostEqual(result["distance_nmi"], d, delta=.3)
        for distance, temp, cf in ((55, -70, 2.2), (80, -70, 1.), (95, -70, None), (35, -38, None)):
            t = np.where(np.hypot(X-36-distance, Y) <= 36, temp, 18.)
            t[R < 6] = -80
            self.assertEqual(dt.shear(t, .5)["CF"], cf)

    def test_no_ocean_embedding(self):
        field = np.full_like(R, 4.)
        self.assertIsNone(dt.embc(field, .5)["CF"])
        field[(R > 28) & (R < 30)] = 15
        field[(R >= 30) & (R < 42)] = -65
        self.assertIsNone(dt.embc(field, .5)["CF"])

    def test_outer_band_and_runtime(self):
        for degrees, temp, gap, bf in ((75, -55, 20, 0.), (110, -48, 20, .5),
                                       (130, -58, 20, 1.), (180, -48, 20, 1.), (200, -60, 3, 0.)):
            t = rainband(degrees, temp, gap)
            start = perf_counter()
            self.assertIsNone(dt.find_eye(t, .5))
            result = dt.classify(t, .5, 15)
            self.assertLess(perf_counter()-start, .05)
            self.assertEqual(result["auto_bf"], bf)


class Integration(unittest.TestCase):
    def run_frame(self, t, prior, *extra):
        history = [dict(utc="2026-06-01T00:00Z", FT=5.), dict(utc="2026-06-01T12:00Z", FT=prior)]
        argv = ["dt", "--local", "fixture", "--storm", "D1", "--dry-run", "--utc", UTC,
                "--center", "15", "130", *extra]
        with (patch.object(sys, "argv", argv), patch.object(hsd, "sample", return_value=t),
              patch.object(hsd, "read_hsd", return_value=({"band_num": 13}, None)),
              patch.object(rules, "load_history", return_value=(None, history)),
              patch.object(hsd, "grid", return_value=(None, None)), patch.object(plot, "render"),
              redirect_stdout(StringIO()) as out):
            dt.main()
            return json.loads(out.getvalue())

    def test_history_and_explicit_embc(self):
        t = np.where(R < 50, -65., 18.)
        auto = self.run_frame(t, 3.)
        self.assertEqual((auto["pattern"], auto["DT"]), ("shear", 3.5))
        self.assertNotIn("EMBC 未启用：12h 前 FT 未达 3.5", auto["triggers"])
        explicit = self.run_frame(t, 3., "--pattern", "embc")
        self.assertIsNone(explicit["DT"])
        self.assertIn("EMBC 未启用：12h 前 FT 未达 3.5", explicit["triggers"])
        self.assertEqual(self.run_frame(t, 3.5)["pattern"], "embc")

    def test_cli_overrides(self):
        t = rainband(180)
        for flags, bf in (([], 1.), (["--bf", ".7"], .7), (["--no-bf"], 0.),
                          (["--no-bf", "--bf", ".5"], .5)):
            report = self.run_frame(t, 4., *flags)
            self.assertEqual(report["BF"], bf)
            self.assertEqual(report["DT"], 4.+bf)
            self.assertEqual("auto_bf" in report["inputs"], "--no-bf" not in flags)
        for pattern in ("curved", "shear"):
            result = self.run_frame(spiral(.9, temp=-72), 4., "--pattern", pattern, "--bf", "1")
            self.assertEqual(result["BF"], 0.)
            self.assertTrue(any("忽略人工 BF" in msg for msg in result["triggers"]))

    def test_auto_bf_independent_of_history(self):
        for previous in (4., 4.5, 5.):
            history = [dict(utc="2026-06-01T00:00Z", FT=previous)]
            data = dict(utc=UTC, pattern="eye", CF=4., auto_bf=1.)
            result = rules.analyze(history, data)
            self.assertEqual((result["BF"], result["DT"]), (1., 5.))
            messages = [s for s in result["triggers"] if "BF" in s]
            self.assertEqual(messages, ["自动外带 BF +1.0"])
            for pattern in ("curved_band", "shear"):
                self.assertEqual(rules.analyze(history, dict(data, pattern=pattern))["BF"], 0.)
