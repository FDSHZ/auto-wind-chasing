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


class TestDT(unittest.TestCase):
    def test_bd(self):
        t = [-81, -80.5, -75.5, -69.5, -63.5, -53.5, -41.5, -30.5, 8.99, 9, 30, 35]
        self.assertEqual(plot.bd_gray(t).tolist(), [85,135,255,0,160,110,60,202,109,242,48,48])

    def test_thresholds(self):
        for level, limit, number in zip(["CMG","W","B","LG","MG","DG","OW"],
                                        [30,30,30,24,24,18,18], [6.5,6,5.5,5,4.5,4.5,4]):
            self.assertEqual(d.eye_number({level: limit}), (level, number))
            self.assertEqual(d.eye_number({level: limit-.01}), (None, None))
        for outer, expected in [(39, "LG"), (41, "B")]:
            t = np.where(R < 10, 10, np.where(R < outer, -65, -60))
            self.assertEqual(d.eye(t, .5)["E_level"], expected)

    def test_two_rings(self):
        t = np.where(R < 10, 12., np.where(R < 15, -67, np.where(R < 40, -58, 20)))
        r = d.eye(t, .5)
        self.assertEqual((r["E_level"], r["ring"], r["E"], r["EA"], r["CF"]),
                         ("LG", "B", 5, 1, 6))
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
        self.assertEqual(result["CF"], 2.5)

    def test_embedded(self):
        for offset, expected in [(10, 5), (18, 4.5), (24, 4), (30, None)]:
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
        self.assertEqual((result["E_level"], result["E"]), ("B", 5.5))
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

    def test_cold_pit_near_open_ocean(self):
        for offset, half_width in ((0, 20), (12, 24)):
            band = np.where(abs(X-offset) < half_width, -67., 18.)
            band[np.hypot(X-offset, Y) < 7] = -46.7
            self.assertIsNone(d.find_eye(band, .5))
            self.assertIsNone(d.eye(band, .5, (160, 160+2*offset)))
        self.assertIsNone(d.eye(ellipse(2, 1.5, temp=-46.7), .5))
        filled = ellipse(15, 15, temp=-60, wall=-67, outer=34)
        self.assertIsNone(d.find_eye(filled, .5))
        self.assertIsNone(d.eye(filled, .5, require_warm=True))

    def test_cold_floor_does_not_count_as_wall(self):
        t = ellipse(15, 15, temp=-60, wall=-67, outer=34)
        result = d.eye(t, .5)
        self.assertEqual(result["E_level"], "DG")
        self.assertLess(result["widths_nmi"]["LG"], 20)
