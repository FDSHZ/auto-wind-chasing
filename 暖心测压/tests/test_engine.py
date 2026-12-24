"""合成眼区、时间继承、五波段特征与权重格式。"""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from 暖心测压 import wc_features as f
from 暖心测压 import wc_inputs as wi
from 暖心测压 import wc_model as m, wc_weights as weights
from 暖心测压.tests.test_bridge import models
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


class Gen2(unittest.TestCase):
    def test_polar_coverage_and_independent_b13(self):
        kelvin = np.full((5, 500, 500), 232.5, np.float32)
        valid = np.zeros((500, 500), bool)
        earth = np.ones_like(valid)
        for i in range(63):
            x = int(250 + 228*np.cos(i*f.STEP))
            y = int(250 + 228*np.sin(i*f.STEP))
            valid[y:y+2, x:x+2] = True
        q = f.polar_5band_quantiles(kelvin, valid, earth, 250., 250.)
        self.assertEqual(q.shape, (5, 18, 5))
        self.assertEqual(q.dtype, np.float32)
        np.testing.assert_array_equal(q[:, -1], 232.5)
        self.assertTrue(np.isnan(q[0, 0]).all())
        self.assertTrue(np.isfinite(q[3]).all())
        valid[y:y+2, x:x+2] = False
        earth[:] = False
        self.assertTrue(np.isnan(f.polar_5band_quantiles(kelvin, valid, earth, 250., 250.)).all())

    def test_blocks_quantization_gate_and_missing(self):
        q = 220. + np.arange(450).reshape(5, 18, 5) / 13.
        d = np.arange(12.)
        win, cross, vza = m.extract_b13_blocks_single(0., 140.7, q, d)
        self.assertEqual((len(win), len(cross), len(vza)), (134, 180, 16))
        np.testing.assert_array_equal(vza, 0.)
        rounded = q.astype("f").astype(float)
        np.testing.assert_array_equal(win[:90], rounded[3].ravel())
        np.testing.assert_array_equal(cross[:40], (rounded[3, :8] - rounded[4, :8]).ravel())
        self.assertEqual(win[90], rounded[3, 0, 0] - rounded[3, 9:12, 0].mean())
        q[3, [9, 4, 5], 0] = np.nan
        vza = m.extract_b13_blocks_single(-25., 175., q, d)[2]
        self.assertTrue(np.isnan(vza[[0, 14, 15]]).all())
        self.assertGreater(vza[1], 0.)
        self.assertLess(vza[1], d[7])

    def test_model_layout_and_inference(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        features, centers = f.describe_with_diag([eye()])
        s = m.summarize_features(features, -24.)
        q = np.full((5, 18, 5), 221., np.float32)
        d = np.arange(12.)
        for kind, flags, kernels in (("v1", 0, 48), ("lat", 26, 49), ("m2", 58, 53), ("m3", 58, 55)):
            models(root, kind)
            path = weights.select_models(kind, root)[0]
            model = m.load_model(path)
            self.assertEqual(m.read_v1m_flags(path), flags)
            self.assertEqual(model.flags, flags)
            count = sum(2 + len(t.spline) for group in model.summaries.values() for t in group)
            count += sum(len(t.mass) for t in model.sequences.values()) + int(flags != 0)
            self.assertEqual(count + 2*len(model.b13_blocks), kernels)
            pred = model.predict(s, 177., q, d)
            self.assertTrue(np.isfinite(pred))
            if flags == 58:
                for args in ((None, q, d), (177., None, d), (177., q, None)):
                    with self.assertRaisesRegex(ValueError, "B13"):
                        model.predict(s, *args)
                self.assertNotEqual(model.predict(s, 177., q + 1, d), pred)
            else:
                self.assertEqual(model.predict(s), pred)
            row = m.predict_ensemble(features, centers[-1], -24., 177., [path], b5_quantiles=q, b13_diags=d)
            self.assertEqual(row["folds"], [pred])
        with self.assertRaisesRegex(ValueError, "混用"):
            m.predict_ensemble(features, centers[-1], -24., 177., [root/"m2_fold0.v1m", path],
                               b5_quantiles=q, b13_diags=d)
        data = path.read_bytes()
        start = len(data) - 3*struct.calcsize("<III7d") - 4
        for count, dim in ((0, 134), (4, 134), (3, 135)):
            path.write_bytes(data[:start] + struct.pack("<II", count, dim) + data[start+8:])
            with self.assertRaisesRegex(ValueError, "B13"):
                m.load_model(path)


class LiveMotion(unittest.TestCase):
    def test_speed_cap_across_dateline(self):
        now = wi.parse_utc("2026-12-24T12:00Z")
        for lat in (0, -45, 62):
            fixes = [(now-11*wi.HOUR, lat, 173), (now-9*wi.HOUR, lat, 179)]
            pts = wi._live_track(fixes, now)
            for lag in LAGS_MIN:
                pos = wi.interp_track(pts, now+lag*wi.HOUR/60)
                east, north = wi.hsd.local_xy(*pos, lat, 179)
                self.assertAlmostEqual(np.hypot(east, north), 65*(9+lag/60), places=7)
                self.assertGreater(east, 0)
                self.assertLess(pos[1], 0)

    def test_live_boundaries_and_stationary(self):
        now = wi.parse_utc("2026-12-24T12:00Z")
        a = (now-24*wi.HOUR, 0, 140)
        b = (now-18*wi.HOUR, 0, 140)
        self.assertAlmostEqual(wi._live_track([b, a], now)[-1][-1], 140)
        for fixes in ([a, a], [b, b], [a, (now-19*wi.HOUR, 0, 141)],
                      [b, (now+wi.HOUR, 0, 141)], [b, (now-25*wi.HOUR, 0, 141)]):
            self.assertIsNone(wi._live_track(fixes, now))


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
