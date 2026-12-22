"""合成眼区、时间继承与标牌边界。"""
import unittest
from unittest.mock import patch

import numpy as np

from 暖心测压 import wc_features as f
from 暖心测压.wc_inputs import classify_quality, LAGS_MIN


def eye(x=260, radius=4, wall=205, minute=0):
    y, u = np.ogrid[:500, :500]
    bt = np.where(np.hypot(u-x, y-250) <= radius, 280, wall)
    return f.Crop(np.stack([bt*100-15000]*4).astype(np.int16), np.ones(bt.shape, bool),
                  250., 250., minute)


class Center(unittest.TestCase):
    def test_large_centroid_and_dog(self):
        with patch.object(f, "_contrast_peak", wraps=f._contrast_peak) as dog:
            giant = eye(radius=16)
            giant.temperature[2:, 250, 266] = 9500  # 245 K，仅有部分质心权重
            d = f.warm_core_geo(giant)
            self.assertFalse(d.sealed_anchor)
            self.assertLess(d.wc_x, 260)
            self.assertGreater(d.wc_x, 259.98)
            dog.assert_not_called()
            self.assertEqual(f.warm_core_geo(eye()).wc_x, 260)
            self.assertEqual(len(dog.call_args.args), 5)
            self.assertFalse(dog.call_args.kwargs)

    def test_closure_and_sealed(self):
        self.assertFalse(f.warm_core_geo(eye(wall=210)).sealed_anchor)
        for c in (eye(wall=211), eye()):
            c.temperature[3, 200, 200] = 5000
            if c.temperature[3, 0, 0] == 5500:
                c.temperature[3, :, 261:] = 13000
            d = f.warm_core_geo(c)
            self.assertTrue(d.sealed_anchor)
            self.assertEqual((d.wc_x, d.wc_y, d.offset_km), (250, 250, 0))

    def test_translation(self):
        for radius in (5, 16):
            for delta in (-12, -8, 0, 10):
                d = f.warm_core_geo(eye(250+delta, radius))
                self.assertEqual((d.wc_x-250-delta, d.wc_y-250), (0., 0.))

    def test_history_refinement_and_no_inheritance(self):
        crops = [eye(260+dx, wall=220, minute=m) for dx, m in zip((5, -4, 0, 3, -6), LAGS_MIN)]
        with patch.object(f, "refine_history", wraps=f.refine_history) as refine:
            feat, ds = f.describe_with_diag([eye(), *crops])
            self.assertEqual(refine.call_count, 5)
            self.assertEqual([d.wc_x for d in ds], [260, 256, 260, 263, 260, 260])
            self.assertEqual(feat.minutes.tolist(), list(LAGS_MIN))
            refine.reset_mock()
            _, ds = f.describe_with_diag([eye(minute=-300), *crops[1:], eye(wall=220)])
            refine.assert_not_called()
            self.assertTrue(all(d.sealed_anchor and d.wc_x == 250 for d in ds[1:]))


class Quality(unittest.TestCase):
    def grade(self, temp, **changes):
        obs = dict(ahi_eye_b16_p97_c=temp-1, ahi_eye_b10_p97_c=temp+1, b13_max_c=-10,
                   b13_eye_minus_cdo_k=50, b13_p95_c=-11, eye_pixels_gt_0c=16)
        return classify_quality(dict(obs, **changes))

    def test_cutoffs_and_veto(self):
        for t, label in ((-7.5, "Good"), (-7.51, "Fair"), (-21.5, "Fair"), (-21.51, "Poor")):
            self.assertEqual(self.grade(t), label)
        for change in (dict(sealed_anchor=True), dict(ahi_eye_b16_p97_c=None),
                       dict(ahi_eye_b10_p97_c=float("inf")), dict(b13_max_c=-20.1),
                       dict(b13_max_c=float("nan")), dict(b13_eye_minus_cdo_k=None),
                       dict(b13_eye_minus_cdo_k=39.99)):
            self.assertEqual(self.grade(0, **change), "Poor")
        self.assertEqual(self.grade(0, b13_max_c=-20, b13_eye_minus_cdo_k=40), "Good")
        self.assertEqual(self.grade(0, degraded_history=True), "Fair")

    def test_promotions(self):
        strong = dict(b13_max_c=5, b13_eye_minus_cdo_k=75)
        for v in (None, 0, 35, 35.01, -1):
            self.assertEqual(self.grade(-12, vza_deg=v, **strong),
                             "Good" if v is None or 0 <= v <= 35 else "Fair")
        for change in (dict(eye_pixels_gt_0c=15), dict(degraded_history=True),
                       dict(b13_max_c=4.9), dict(b13_eye_minus_cdo_k=74.9)):
            self.assertEqual(self.grade(-12, **dict(strong, **change)), "Fair")
        for peak, p95, label in ((-5, None, "Fair"), (-10, -20, "Fair"), (-10, -19, "Poor"),
                                 (-6, None, "Poor")):
            self.assertEqual(self.grade(-22, b13_max_c=peak, b13_p95_c=p95,
                                        b13_eye_minus_cdo_k=55), label)
        self.assertEqual(self.grade(-22, b13_max_c=0, b13_eye_minus_cdo_k=54.99), "Poor")
