import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as d
import dvorak_plot as plot
import hsd_inputs as hsd


Y, X = np.mgrid[-80:80.5:.5, -80:80.5:.5]
R = np.hypot(X, Y)


def ellipse(a, b, temp=15, wall=-66, outer=64):
    return np.where((X/a)**2+(Y/b)**2 < 1, temp, np.where(R < outer, wall, 25))


def measure_fields(*fields, **options):
    args = argparse.Namespace(center=[15., 140.], local=["B13"], utc="latest",
                              pattern="auto", no_auto_eye=False, search=45,
                              storm=None, output=None, no_bf=True, **options)
    with (patch.object(hsd, "read_hsd", return_value=({"band_num": 13}, None)),
          patch.object(hsd, "grid", return_value=(None, None)),
          patch.object(hsd, "sample", side_effect=fields)):
        return d.measure(args, argparse.ArgumentParser())[0]


class TestDT(unittest.TestCase):
    def test_layer_coverage_from_zero(self):
        for scale, base, upper in [(d.EYE, "OW", "DG"), (d.EYE, "MG", "LG"),
                                   (d.EYE, "LG", "B"), (d.EYE, "B", "W"),
                                   (d.EYE, "W", "CMG"), (d.EMBC, "DG", "LG"),
                                   (d.EMBC, "LG", "B")]:
            minimum, number = scale[base]
            limit, grade = scale[upper]
            with self.subTest(base=base, upper=upper, limit=limit):
                widths = np.linspace(0, limit, 11)
                values = [d._layer_number({base: minimum, upper: w}, scale)[1]
                          for w in widths[1::2]]
                self.assertEqual(values, [max(4., number+i/10) for i in range(-2, 3)])
                self.assertEqual(d._layer_number({base: minimum, upper: limit-.001}, scale),
                                 (base, number+.2))
                top = 6.5 if scale is d.EYE else 5.
                expected = top if grade == top else round(grade-.25, 1)
                self.assertEqual(d._layer_number({base: minimum, upper: limit}, scale), (upper, expected))

    def test_layer_thickness_floor(self):
        for scale, level in [(d.EYE, "MG"), (d.EYE, "W"), (d.EMBC, "LG")]:
            minimum, number = scale[level]
            values = [d._layer_number({level: w}, scale)[1]
                      for w in (minimum, 1.5*minimum, 60, 80)]
            self.assertEqual(values, [round(number-.25, 1), number-.1, number, number])
        self.assertEqual(d.eye_number({"LG": 80, "B": 3}), ("LG", 5.))
        self.assertEqual(d.eye_number({"LG": 80, "B": 27}), ("LG", 5.2))

    def test_eye_adjustment_midpoints_and_warm_boundary(self):
        peaks = [12., -10.75, -36., -47.5, -58.5, -66.5, -72.5]
        ow = np.linspace(-30.5, 9., 395, endpoint=False)
        for ring, row in d.EA.items():
            with self.subTest(ring=ring):
                self.assertEqual([d._eye_adjustment(ring, c) for c in peaks[:len(row)]], list(row))
                self.assertEqual(d._eye_adjustment(ring, 18.), row[0])
                mean = np.mean([d._eye_adjustment(ring, c) for c in ow])
                self.assertEqual(round(mean, 1), row[1])
                self.assertEqual(d._eye_adjustment(ring, 9.), round((row[0]+row[1])/2, 1))
                for delta in (.6, 1.8, 3.):
                    pair = [d._eye_adjustment(ring, 9. + sign*delta) for sign in (-1, 1)]
                    self.assertAlmostEqual(sum(pair), row[0]+row[1])
        self.assertEqual([d._eye_adjustment("B", c) for c in np.linspace(6, 12, 6)],
                         [.5, .6, .7, .8, .9, 1.])

    def test_filled_eye_discrete_threshold(self):
        # Selection follows the discrete B threshold even when rounded E is identical.
        field = ellipse(6, 6, temp=-46., wall=-66., outer=36.0)
        result = d.eye(field, .5)
        self.assertEqual((result["E_level"], result["E"]), ("LG", 5.2))
        self.assertIsNone(d._valid_eye(field, .5, "filled"))
        field = ellipse(6, 6, temp=-46., wall=-66., outer=36.5)
        result = d._valid_eye(field, .5, "filled")
        self.assertEqual((result["E_level"], result["E"]), ("B", 5.2))

    def test_embedded_depth_ramp(self):
        # Straight cold half-plane, edge 10.5 pixels from center.
        t = np.full((61, 61), -66.)
        t[:, 41:] = 10.
        self.assertIsNone(d.embc(t, 23.99/10.5)["CF"])
        self.assertEqual(d.embc(t, 24/10.5)["CF"], 4.2)
        for level, expected in [("DG", 4.), ("MG", 4.), ("LG", 4.2), ("B", 5.), ("W", 5.)]:
            self.assertEqual(d._layer_number({level: d.EMBC[level][0]}, d.EMBC), (level, expected))
        for depth, expected in [(30, [4.2, 4.7, 4.7]), (36, [4.7, 5., 5.])]:
            values = [d.embc(t, (depth+delta)/10.5)["CF"] for delta in (-.001, 0, .001)]
            self.assertEqual(values, expected)

    def test_bd(self):
        t = [-81, -80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 8.99, 9, 30, 35]
        self.assertEqual(plot.bd_gray(t).tolist(), [85,135,255,0,160,110,60,202,109,242,48,48])

    def test_thresholds(self):
        for level, limit, number in zip(["CMG","W","B","LG","MG","DG","OW"],
                                        [30,30,30,24,24,18,18], [6.5,6,5.5,5,4.5,4.5,4]):
            self.assertEqual(d.EYE[level], (limit, number))
            expected = 6.5 if level == "CMG" else max(4., round(number-.25, 1))
            self.assertEqual(d.eye_number({level: limit}), (level, expected))
            self.assertEqual(d.eye_number({level: limit-.01}), (None, None))
        for outer, expected in [(39, "LG"), (41, "B")]:
            t = np.where(R < 10, 10, np.where(R < outer, -65, -60))
            self.assertEqual(d.eye(t, .5)["E_level"], expected)

    def test_two_rings(self):
        t = np.where(R < 10, 12., np.where(R < 15, -67, np.where(R < 40, -58, 20)))
        r = d.eye(t, .5)
        self.assertEqual((r["E_level"], r["ring"], r["E"], r["EA"], r["CF"]),
                         ("LG", "B", 4.8, 1, 5.8))
        self.assertLess(r["widths_nmi"]["B"], 6)
        self.assertGreater(r["widths_nmi"]["LG"], 24)

    def test_shape(self):
        big = d.eye(ellipse(24, 24), .5)
        self.assertGreater(big["major_nmi"], 45)
        self.assertEqual((big["raw_EA"], big["EA"]), (1, 0))
        narrow = d.eye(ellipse(18, 9), .5)
        self.assertAlmostEqual(narrow["ratio"], .5, delta=.04)
        self.assertEqual((narrow["raw_EA"], narrow["EA"]), (1, -.5))
        negative = d.eye(ellipse(18, 9, -59), .5)
        self.assertEqual((negative["raw_EA"], negative["EA"]), (-.5, -.5))
        weak = d.eye(ellipse(18, 9, wall=-45), .5)
        self.assertEqual((weak["E"], weak["EA"]), (4.5, 0))

    def test_eye_geometry_and_start(self):
        gap = np.where(R < 15 + 5*np.cos(5*np.arctan2(Y, X)), 15., -72.)
        for field in (gap, ellipse(30, 30, wall=-45), ellipse(43, 43), ellipse(20, 7),
                      ellipse(33, 18, wall=-72, outer=70)):
            self.assertIsNone(d.eye(field, .5))
        for field in (ellipse(24, 24), ellipse(18, 9), ellipse(10, 10, wall=-45)):
            self.assertFalse(d.eye(field, .5)["cold_start_ok"])
        self.assertTrue(d.eye(ellipse(10, 10, wall=-55), .5)["cold_start_ok"])

    def test_thick_mg_stadium_recenter(self):
        y, x = np.mgrid[-110:110.5:.5, -110:110.5:.5]
        centered = np.select([(x/35)**2 + (y/28)**2 < 1, np.hypot(x, y) < 92],
                             [14., -45.], 20.)
        field = np.roll(centered, 16, axis=1)
        self.assertEqual(d.find_eye(field, .5, with_stage=True), ((220, 236), False))
        report = measure_fields(field, centered)
        self.assertEqual((report["center_source"], report["pattern"], report["CF"]),
                         ("ir_eye", "eye", 4.5))
        np.testing.assert_allclose(report["center"], hsd.xy_to_latlon(8*hsd.NMI_KM, 0, 15, 140))
        self.assertEqual((report["eye_c"], report["E_level"]), (14., "MG"))
        self.assertGreaterEqual(report["widths_nmi"]["MG"], 55)
        self.assertAlmostEqual(report["major_nmi"], 70, delta=1)
        self.assertAlmostEqual(report["minor_nmi"], 56, delta=1)
        self.assertFalse(report["cold_start_ok"])

    def test_sloped_mg_stadium_uses_dg_inner_wall(self):
        y, x = np.mgrid[-110:110.5:.5, -110:110.5:.5]
        centered = np.select([(x/37)**2 + (y/30)**2 < 1, (x/46)**2 + (y/38)**2 < 1,
                              np.hypot(x, y) < 94], [10., -36., -45.], 20.)
        field = np.roll(centered, 16, axis=1)
        self.assertEqual(d.find_eye(field, .5, with_stage=True), ((220, 236), False))
        polar, dr = d.rays(centered, (220, 220), .5, 75)
        outer = d.closed_run(polar < -41.5, with_inner=True)[2]
        self.assertAlmostEqual(d.diameters(outer*dr)[0], 92, delta=1)
        report = measure_fields(field, centered)
        self.assertEqual((report["center_source"], report["ring"], report["E_level"],
                          report["eye_c"], report["CF"]), ("ir_eye", "DG", "MG", 10., 4.5))
        self.assertAlmostEqual(report["major_nmi"], 74, delta=1)
        self.assertGreaterEqual(report["widths_nmi"]["MG"], 42)
        np.testing.assert_allclose(report["center"], hsd.xy_to_latlon(8*hsd.NMI_KM, 0, 15, 140))

    def test_mg_rejects_rainband_gap_and_cold_pit(self):
        gap = np.select([R < 6, R < 7, R < 56], [-20., -42., -36.], 20.)
        pit = ellipse(6, 6, temp=-25., wall=-45., outer=38.25)
        self.assertEqual(d.eye(gap, .5)["E_level"], "DG")
        self.assertEqual(d.eye(pit, .5)["widths_nmi"]["MG"], 32)
        for centered in (gap, pit):
            field = np.roll(centered, 32, axis=1)
            self.assertIsNone(d.find_eye(field, .5))
            self.assertEqual(measure_fields(field)["center_source"], "initial_guess")

    def test_mg_limits_before_and_after_resampling(self):
        valid = ellipse(5, 5, temp=-5., wall=-45., outer=47.5)
        field = np.roll(valid, 32, axis=1)
        self.assertEqual(d.eye(valid, .5)["widths_nmi"]["MG"], 42)
        self.assertEqual(measure_fields(field, valid)["center_source"], "ir_eye")
        for temp, outer in [(-5.1, 47.5), (-5., 47.)]:
            with self.subTest(temp=temp, outer=outer):
                weak = ellipse(5, 5, temp=temp, wall=-45., outer=outer)
                self.assertEqual(d.eye(weak, .5)["E_level"], "MG")
                self.assertIsNone(d.find_eye(np.roll(weak, 32, axis=1), .5))
                self.assertEqual(measure_fields(field, weak)["center_source"], "initial_guess")
        colder = ellipse(5, 5, temp=-5., wall=-55., outer=47.5)
        result = d.eye(colder, .5)
        self.assertEqual((result["E_level"], result["widths_nmi"]["MG"]), ("LG", 42))
        self.assertEqual(measure_fields(field, colder)["center_source"], "ir_eye")

    def test_thin_lg_filament_only_supports_ow_at_fixed_center(self):
        square = np.maximum(abs(X), abs(Y))
        centered = np.select([square < 6, square <= 6, R < 55], [12., -55., 0.], 20.)
        field = np.roll(centered, 32, axis=1)
        self.assertEqual(d.find_eye(field, .5, with_stage=True), ((160, 192), False))
        self.assertEqual(d.eye(centered, .5, require_warm=True)["E_level"], "OW")
        self.assertEqual(measure_fields(field, centered)["center_source"], "initial_guess")

    def test_single_eye_candidate_formats(self):
        point = (160, 192)
        warm = ellipse(6, 6)
        filled = ellipse(3, 3, temp=-46., wall=-72.)
        for candidate, centered in [(point, warm), ((point,), warm), ((point, False), warm),
                                    ((point, True), filled)]:
            with self.subTest(candidate=candidate), patch.object(d, "find_eye", return_value=candidate):
                report = measure_fields(np.roll(centered, 32, axis=1), centered)
                self.assertEqual(report["center_source"], "ir_eye")

    def test_reject_thin_or_oversized_stadium(self):
        for field in (ellipse(30, 30, wall=-45), ellipse(43, 43),
                      ellipse(32, 20, wall=-45, outer=78),
                      ellipse(30, 30, temp=-32, wall=-45, outer=78)):
            self.assertIsNone(d.eye(field, .5))
            self.assertIsNone(d.find_eye(field, .5))
            self.assertNotEqual(measure_fields(field)["pattern"], "eye")

    def test_warm_wall_priority_and_retry(self):
        field = np.full_like(R, -45.)
        left, right = np.hypot(X+34, Y), np.hypot(X-34, Y)
        field[left < 33] = -60.
        field[left < 6] = 10.
        field[right < 4] = 14.  # Leave 42 nmi of MG before the eastern edge.
        self.assertEqual(list(d.find_eye(field, .5, all_candidates=True)),
                         [(160, 92), (160, 228)])
        thin = ellipse(30, 30, wall=-45)
        report = measure_fields(field, thin, ellipse(4, 4, temp=14, wall=-45))
        self.assertEqual((report["center_source"], report["E_level"]), ("ir_eye", "MG"))
        self.assertGreater(report["center"][1], 140.)
        field[left < 40] = -72.
        field[left < 3] = -46.
        self.assertEqual(list(d.find_eye(field, .5, all_candidates=True, with_stage=True)),
                         [((160, 228), False), ((160, 92), True)])
        report = measure_fields(field, thin, ellipse(3, 3, temp=-46, wall=-72))
        self.assertEqual((report["center_source"], report["eye_c"]), ("ir_eye", -46.))

    def test_stadium_eye_and_inner_low_cloud(self):
        result = d.eye(ellipse(33, 31, wall=-72, outer=70), .5)
        self.assertEqual((result["E_level"], result["ring"], result["EA"]), ("W", "W", 0))
        self.assertGreater(result["major_nmi"], 56)
        self.assertFalse(result["cold_start_ok"])
        # The small warm patch closes at OW, but the W wall is over 80 nmi across.
        field = ellipse(43, 43, temp=0, wall=-72, outer=78)
        field[R < 10] = 15
        self.assertIsNone(d.eye(field, .5))

    def test_cool_sea_and_ow_cover(self):
        sea = np.where(np.hypot(X-65, Y) < 35, -65., 5.)
        for allowed in (None, True):
            result = d.classify(sea, .5, 25, allow_embc=allowed)
            self.assertEqual(result["pattern"], "shear")
            self.assertAlmostEqual(result["distance_nmi"], 30, delta=.5)
        self.assertIsNone(d.embc(np.where(R < 20, -25., -45.), .5)["CF"])
        self.assertIsNone(d.embc(np.where(R < 2, 5., -45.), .5)["CF"])
        self.assertIsNone(d.embc(np.where(R < 10, -25., -45.), .5)["CF"])
        self.assertEqual(set(d.EMBC), {"W", "B", "LG", "MG", "DG"})

    def test_short_cold_band_fallback(self):
        field = np.full_like(R, 15.)
        for cut, wraps, cf, expected in [(-41.5, .37, 3., "shear"), (-53.5, .37, 3., "shear"),
                                         (-30.5, .37, 3., "curved_band"), (-41.5, .38, 3., "curved_band"),
                                         (-41.5, .37, 2., "curved_band"), (-41.5, .37, None, "curved_band")]:
            band = dict(pattern="curved_band", band_cut=cut, wraps=wraps, CF=2.)
            with (self.subTest(cut=cut, wraps=wraps, cf=cf),
                  patch.object(d, "curved_band", return_value=band),
                  patch.object(d, "shear", return_value=dict(pattern="shear", CF=cf))):
                self.assertEqual(d.classify(field, .5, 20)["pattern"], expected)
                self.assertIs(d.classify(field, .5, 20, "curved"), band)

    def test_shear_ignores_small_warm_fragment(self):
        t = np.where(np.hypot(X-60, Y) < 30, -65., 15.)
        t[np.hypot(X+15, Y) < 11] = -48.
        result = d.shear(t, .5)
        self.assertAlmostEqual(result["distance_nmi"], 30, delta=.5)
        self.assertEqual(result["CF"], 2.7)

    def test_shear_measures_lg_core_under_anvil(self):
        anvil = np.where(R < 70, -35., 18.)
        anvil[R < 55] = -48.
        for offset, radius, temp, distance, cf in [(55, 15, -57., 40, 2.5),
                                                    (35, 15, -53.5, 20, 3.),
                                                    (15, 25, -57., -10, 3.),
                                                    (5, 30, -57., -25, 3.4)]:
            with self.subTest(distance=distance):
                field = np.where(np.hypot(X-offset, Y) < radius, temp, anvil)
                result = d.shear(field, .5)
                self.assertEqual(result["CF"], cf)
                self.assertAlmostEqual(result["distance_nmi"], distance, delta=.5)
                ruler = result["ruler"]
                self.assertAlmostEqual(np.hypot(ruler["dx_nmi"], ruler["dy_nmi"]),
                                       abs(result["distance_nmi"]))
        for field in (anvil, np.where(R < 10, -72., anvil)):
            result = d.shear(field, .5)
            self.assertEqual(result["CF"], 2.5)
            self.assertAlmostEqual(result["distance_nmi"], -70, delta=.5)

    def test_shear_lg_area_and_pixel_edge_limits(self):
        field = np.full((101, 101), -45.)
        field[43:57, 38:63] = -53.5  # 14 x 25 nmi
        self.assertEqual(d.shear(field, 1)["CF"], 3.)
        field[43, 38] = -45.
        self.assertEqual(d.shear(field, 1)["CF"], 2.5)
        for step, col, edge, cf in [(8, 48, -20, 3.2), (2, 53, 5, 3.),
                                    (4, 58, 30, 2.8), (1, 88, 37.5, 2.6)]:
            field.fill(-45.)
            field[:, col:] = -57.
            result = d.shear(field, step)
            self.assertEqual((result["distance_nmi"], result["CF"]), (edge, cf))
            self.assertEqual(result["ruler"], dict(dx_nmi=edge, dy_nmi=0.))

    def test_embedded(self):
        for offset, expected in [(10, 5.), (18, 4.6), (24, 4.2), (30, None)]:
            dist = np.hypot(X-offset, Y)
            t = np.where(dist < 47, -66, np.where(dist < 50, -59, np.where(dist < 52, -37, 22)))
            r = d.embc(t, .5)
            self.assertAlmostEqual(r["depths_nmi"]["B"], 47-offset, delta=.3)
            self.assertEqual(r["CF"], expected)
        self.assertIsNone(d.embc(np.where(R < 1, 20, -82), .5)["CF"])

    def test_center_and_open_ocean(self):
        radius = np.hypot(X-11, Y+6)
        t = np.where(radius < 7, 12., np.where(radius < 26, -74, 30))
        np.testing.assert_allclose(d.find_eye(t, .5), (148, 182), atol=.1)
        t[147:150, 182:] = 30
        self.assertIsNone(d.find_eye(t, .5))

    def test_offset_stadium_and_candidate_retry(self):
        def field(offset):
            t = np.where(np.hypot(X+offset-28, Y) < 30, 12., -72.)
            t[(X+offset == -36) & (abs(Y) < 2)] = 20.
            return t

        stadium = np.where(np.hypot(X-28, Y) < 30, 12., -72.)
        np.testing.assert_allclose(d.find_eye(stadium, .5), (160, 216))
        self.assertIsNone(d.find_eye(stadium, .5, search=27))
        np.testing.assert_allclose(d.find_eye(field(0), .5), (160, 88))
        args = argparse.Namespace(center=[15., 140.], local=["B13"], utc="latest",
                                  pattern="eye", no_auto_eye=False, search=45,
                                  storm=None, output=None, no_bf=True)
        with patch.object(hsd, "read_hsd", return_value=({"band_num": 13}, None)), \
             patch.object(hsd, "grid", return_value=(None, None)), \
             patch.object(hsd, "sample", side_effect=[field(0), field(-36), field(28)]):
            report, _ = d.measure(args, argparse.ArgumentParser())
        self.assertEqual(report["center_source"], "ir_eye")
        np.testing.assert_allclose(report["center"], hsd.xy_to_latlon(28*hsd.NMI_KM, 0, *args.center))
        self.assertAlmostEqual(report["major_nmi"], 60, delta=1)

    def test_split_warm_cavity(self):
        # A thin DG strip closes the eastern pocket. The broad LG belt
        # starts 45 nmi to the west and surrounds a highly elongated cavity.
        cavity = ((X+17)/28)**2 + (Y/12)**2 < 1
        t = np.where(cavity, 0., -58.)
        t[cavity & (abs(X+9) < 1.5)] = -36.
        self.assertIsNone(d.eye(t, .5))

        # A valid elliptical LG wall cannot supply E to a detached thin DG ring.
        t = np.select([R < 6, R < 8, (X/22)**2+(Y/12)**2 < 1], [15., -36., 0.], -58.)
        result = d.eye(t, .5)
        self.assertEqual((result["ring"], result["E_level"]), ("LG", "LG"))
        self.assertAlmostEqual(result["ruler"]["chord_deg_nmi"][1], 22, delta=1)

    def test_branches_and_gaps(self):
        mask = np.zeros((360, 40), bool)
        mask[:, 15:30] = True
        mask[10:20, 5:10] = True
        mask[9, 5:15] = True
        inside, outside = d.closed_run(mask)
        self.assertEqual((outside-inside).min(), 15)
        mask[180] = False
        mask[180, :10] = True
        self.assertIsNone(d.closed_run(mask))

    def test_floor_can_supply_width_but_not_a_boundary(self):
        mask = np.zeros((360, 80), bool)
        mask[:, 5:20] = True
        mask[30:60, :5] = True
        mask[:, 35:70] = True
        floor = np.full(360, 5)
        start, end, boundary = d.closed_run(mask, floor, with_inner=True)
        np.testing.assert_array_equal(boundary, 35)
        np.testing.assert_array_equal(end-start, 35)
        _, _, (near, far) = d.closed_run(mask, floor, with_fallback=True)
        np.testing.assert_array_equal(near, floor)
        np.testing.assert_array_equal(far, 20)
        mask[:, 35:] = False
        self.assertIsNone(d.closed_run(mask, floor, with_inner=True)[2])

    def test_spiral_width_falls_back_to_inner_wall(self):
        y, x = np.mgrid[-130:130.5:.5, -130:130.5:.5]
        radius = np.hypot(x, y)
        angle = np.arctan2(y, x) % (2*np.pi)
        spiral = 52 + 2*angle
        # A broad bridge distorts the widest path. A narrow one leaves it
        # regular, but only a cold gap lets it supply the inner ring's E.
        for bridge, gap, fallback in [(240, -58, True), (10, 15, True), (10, -58, False)]:
            with self.subTest(bridge=bridge, gap=gap):
                field = np.select([radius < 10, radius < 39, radius < 43,
                                   (radius < spiral) & (angle > np.deg2rad(bridge)),
                                   radius < spiral+42], [15, -78, -72, gap, -72], 20)
                polar, dr = d.rays(field, (260, 260), .5, 130)
                start, end = d.closed_run(polar < -69.5)
                self.assertGreater((end-start).min()*dr, 40)
                self.assertEqual(d._wall_geometry(start*dr, max_major=None) is None, bridge == 240)
                result = d.eye(field, .5)
                self.assertEqual((result["ring"], result["E_level"], result["E"]), ("CMG", "W", 6.2))
                widths = result["widths_nmi"]
                self.assertAlmostEqual(widths["CMG"], 29, delta=1)
                self.assertAlmostEqual(widths["W"], 33 if fallback else 42, delta=1)
                _, left, right = result["ruler"]["chord_deg_nmi"]
                self.assertEqual(right-left, widths["W"])
                self.assertEqual(left < 11, fallback)

    def test_cdg(self):
        result = d.eye(ellipse(12, 12, wall=-85), .5)
        self.assertEqual((result["ring"], result["CF"]), ("CMG", 7.5))

    def test_disjoint_rings(self):
        t = np.select([R < 10, R < 18, R < 23, R < 50], [15, -68, -58, -68], 25)
        result = d.eye(t, .5)
        self.assertEqual((result["E_level"], result["ring"]), ("LG", "B"))
        self.assertAlmostEqual(result["widths_nmi"]["B"], 27, delta=1)
        self.assertAlmostEqual(result["major_nmi"], 20, delta=1)

    def test_double_eyewall(self):
        t = np.select([R < 10, R < 18, R < 23, R < 58], [15, -68, -58, -68], 25)
        result = d.eye(t, .5)
        self.assertAlmostEqual(result["widths_nmi"]["B"], 35, delta=1)
        self.assertEqual((result["E_level"], result["E"]), ("B", 5.3))
        self.assertAlmostEqual(result["major_nmi"], 20, delta=1)
        # A cold bridge forces both paths to share a seed.
        t[(X > 0) & (abs(Y) < 2) & (R >= 18) & (R < 23)] = -68
        bridged = d.eye(t, .5)
        self.assertAlmostEqual(bridged["widths_nmi"]["B"], 35, delta=1)
        self.assertAlmostEqual(bridged["major_nmi"], 20, delta=1)

    def test_hub_cloud(self):
        t = ellipse(10, 10, temp=0)
        t[(R < 10) & (X > 5)] = 15
        t[R < 3] = -35
        center = d.find_eye(t, .5)
        np.testing.assert_allclose(center, (160, 160), atol=.1)
        result = d.eye(t, .5, center)
        self.assertAlmostEqual(result["widths_nmi"]["DG"], 54, delta=1)
        self.assertEqual(result["eye_c"], 15)

    def test_stadium_eye(self):
        for cold in (-83, -78):
            with self.subTest(cold=cold):
                t = ellipse(10, 10, wall=-72)
                t[(R >= 24) & (R < 27)] = cold
                result = d.eye(t, .5)
                self.assertEqual((result["ring"], result["EA"]), ("W", 1))
                self.assertAlmostEqual(result["major_nmi"], 20, delta=1)

    def test_offset_cloud_filled_pinhole(self):
        for peak, level, wall, number, ea in [(-46., "MG", -72., 5.8, .1),
                                              (-58., "LG", -78., 6.5, 0.),
                                              (-38., "DG", -66., 5.3, 0.),
                                              (-58., "LG", -66., 5.3, -.5)]:
            with self.subTest(peak=peak, wall=wall):
                centered = ellipse(3, 3, temp=peak, wall=wall, outer=45)
                field = np.roll(centered, 16, axis=1)
                self.assertIsNone(d.find_eye(field, .5, search=7))
                self.assertEqual(d.find_eye(field, .5), (160, 176))
                report = measure_fields(field, centered)
                self.assertEqual((report["center_source"], report["pattern"]), ("ir_eye", "eye"))
                np.testing.assert_allclose(report["center"], hsd.xy_to_latlon(8*hsd.NMI_KM, 0, 15, 140))
                self.assertAlmostEqual(report["minor_nmi"], 6, delta=1)
                self.assertGreaterEqual(report["widths_nmi"][report["E_level"]], 30)
                self.assertEqual((report["eye_level"], report["E"], report["EA"], report["CF"]),
                                 (level, number, ea, round(number+ea, 1)))

    def test_warm_eye_precedes_cloud_filled_eye(self):
        field = np.full_like(R, -72.)
        field[np.hypot(X-22, Y) < 3] = -46.
        field[np.hypot(X+22, Y) < 5] = 12.
        np.testing.assert_allclose(d.find_eye(field, .5), (160, 116))
        report = measure_fields(field, np.roll(field, 44, axis=1))
        self.assertEqual(report["eye_level"], "WMG")
        self.assertLess(report["center"][1], 140.)

        # A single hot pixel fails the warm recheck. Continue to the MG eye.
        field[np.hypot(X+22, Y) < 5] = -72.
        field[160, 116] = 12.
        self.assertEqual(list(d.find_eye(field, .5, all_candidates=True)), [(160, 116), (160, 204)])
        report = measure_fields(field, np.roll(field, 44, axis=1), np.roll(field, -44, axis=1))
        self.assertEqual((report["center_source"], report["eye_level"]), ("ir_eye", "MG"))
        self.assertGreater(report["center"][1], 140.)

    def test_cloud_filled_eye_must_still_be_strong_after_resampling(self):
        initial = np.roll(ellipse(6, 6, temp=-46., wall=-72., outer=45), 16, axis=1)
        weak = ellipse(6, 6, temp=-46., wall=-72., outer=32)
        self.assertEqual(d.find_eye(initial, .5), (160, 176))
        self.assertEqual(d.eye(weak, .5)["E"], 5.2)
        report = measure_fields(initial, weak)
        self.assertEqual(report["center_source"], "initial_guess")
        self.assertNotEqual(report["pattern"], "eye")

    def test_cloud_filled_eye_after_auxiliary_fix(self):
        centered = ellipse(3, 3, temp=-58, wall=-78, outer=45)
        target = [15., 141.]
        with patch.object(d.center_fix, "microwave_fix", return_value=dict(used=True, advected_center=target)):
            report = measure_fields(np.full_like(R, 18.), np.roll(centered, 16, axis=1),
                                    centered, mw_fix=True)
            outside = np.roll(centered, (24, 24), axis=(0, 1))
            rejected = measure_fields(np.full_like(R, 18.), outside, mw_fix=True)
        self.assertEqual((report["center_source"], report["pattern"], report["CF"]),
                         ("mw_archer", "eye", 6.5))
        np.testing.assert_allclose(report["center"], hsd.xy_to_latlon(8*hsd.NMI_KM, 0, *target))
        self.assertEqual(rejected["center"], target)
        self.assertNotEqual(rejected["pattern"], "eye")

    def test_open_spiral_in_cold_wall(self):
        radius = np.hypot(X-8, Y)
        angle = np.arctan2(Y, X-8)
        field = np.select([radius < 3, radius < 50], [-46., -78.], 18.)
        channel = (radius >= 2) & (radius < 51) & (abs(angle-radius/20) < .15)
        field[channel] = -58.
        self.assertIsNone(d.find_eye(field, .5))
        report = measure_fields(field)
        self.assertEqual(report["center_source"], "initial_guess")
        self.assertNotEqual(report["pattern"], "eye")

    def test_cold_pit_near_open_ocean(self):
        for offset, half_width in ((0, 20), (12, 24)):
            band = np.where(abs(X-offset) < half_width, -67., 18.)
            band[np.hypot(X-offset, Y) < 7] = -46.7
            self.assertIsNone(d.find_eye(band, .5))
            self.assertIsNone(d.eye(band, .5, (160, 160+2*offset)))
            self.assertNotEqual(measure_fields(band)["pattern"], "eye")
        self.assertIsNone(d.eye(ellipse(2, 1.5, temp=-46.7), .5))
        filled = ellipse(15, 15, temp=-60, wall=-67, outer=34)
        self.assertIsNone(d.find_eye(filled, .5))
        self.assertIsNone(d.eye(filled, .5, require_warm=True))

    def test_cold_floor_does_not_count_as_wall(self):
        t = ellipse(15, 15, temp=-60, wall=-67, outer=34)
        result = d.eye(t, .5)
        self.assertEqual(result["E_level"], "DG")
        self.assertLess(result["widths_nmi"]["LG"], 20)

    def test_weak_cloud_filled_eye_only_at_fixed_center(self):
        for peak, outer, number in [(-60., 34, 4.6), (-46., 42, 5.2)]:
            filled = ellipse(15, 15, temp=peak, wall=-67, outer=outer)
            fixed = measure_fields(filled)
            self.assertEqual((fixed["center_source"], fixed["E"]), ("initial_guess", number))
            field = np.roll(filled, 40, axis=1)
            self.assertIsNone(d.find_eye(field, .5))
            self.assertNotEqual(measure_fields(field)["pattern"], "eye")
        self.assertIsNone(d.eye(ellipse(3, 3, temp=-46., wall=-67, outer=30), .5))

    def test_asymmetric_cold_cap_rejects_pinhole(self):
        field = ellipse(3, 3, temp=-46., wall=-72., outer=np.where(X > 0, 36, 78))
        self.assertIsNone(d.eye(field, .5))
        self.assertIsNone(d.find_eye(field, .5))

    def test_one_sided_outflow_anvil_keeps_pinhole(self):
        xs = np.arange(-150, 150.5, .5)
        gx, gy = np.meshgrid(xs, xs)
        radius = np.hypot(gx, gy)
        for peak in (-46., -58.):
            with self.subTest(peak=peak):
                cold = (gx <= 0) | (radius < 58)
                centered = np.select([radius < 3, cold], [peak, -78.], 18.)
                field = np.roll(centered, 14, axis=1)
                self.assertEqual(d.find_eye(field, .5), (300, 314))
                report = measure_fields(field, centered)
                self.assertEqual((report["center_source"], report["pattern"], report["CF"]),
                                 ("ir_eye", "eye", 6.6 if peak == -46 else 6.5))
