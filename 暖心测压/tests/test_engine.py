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


def gray_eye(peak=225., wall=211., y=250., minute=0):
    v, u = np.ogrid[:500, :500]
    inside = np.hypot(u - 260, v - y) <= 4
    crop = eye(minute=minute)
    crop.temperature[:] = np.rint(np.where(inside, peak, wall) * 100 - 15000)
    crop.temperature[2, inside] = 7700  # B10 227 K
    return crop, f.AnchorB13.from_kelvin(np.where(inside, 230., 205.))


class Center(unittest.TestCase):
    def test_large_centroid_and_dog(self):
        with patch.object(f, "warm_contrast", wraps=f.warm_contrast) as dog:
            giant = eye(radius=16)
            giant.temperature[2:, 250, 266] = 9500  # 245 K，仅有部分质心权重
            d = f.warm_core_geo(giant)
            self.assertFalse(d.sealed_anchor)
            self.assertLess(d.wc_x, 260)
            self.assertGreater(d.wc_x, 259.98)
            dog.assert_not_called()
            small = eye()
            self.assertEqual(f.warm_core_geo(small).wc_x, 260)
            dog.assert_called_once()
            self.assertIs(dog.call_args.args[0], small)
            self.assertEqual(dog.call_args.args[1:], (259, 249))
            points = np.mgrid[-6:7, -6:7].reshape(2, -1) + 64
            np.testing.assert_array_equal(dog.call_args.kwargs["_points"], points)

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


class GeoG2(unittest.TestCase):
    def test_polar_scale_rounding_and_motion_window(self):
        crop = eye()
        crop.temperature.fill(5007)
        for fused, expected in ((True, 200.0699920654297), (False, 200.07000732421875)):
            with patch.object(f, "_FUSED", fused):
                np.testing.assert_array_equal(f.polar_scan(crop, 250., 250.), expected)
        with patch.object(f, "motion_features", wraps=f.motion_features) as motion:
            features, _ = f.describe_with_diag([eye(minute=-261), eye(minute=-130), crop])
            motion.assert_called_once()
            self.assertEqual(motion.call_args.args[2], 130.)
            self.assertTrue(np.isnan(features.groups["motion"][1]).all())

    def test_anchor_quantization_and_shape(self):
        kelvin = np.full((500, 500), np.nan)
        kelvin[0, :6] = [np.inf, -np.inf, 225.125, 225.375, -200., 500.]
        anchor = f.AnchorB13.from_kelvin(kelvin)
        self.assertEqual(anchor.temperature.dtype, np.int16)
        self.assertEqual(anchor.valid.dtype, np.uint8)
        np.testing.assert_array_equal(anchor.valid, np.isfinite(kelvin))
        np.testing.assert_array_equal(anchor.temperature[0, :7],
                                      [10000, 10000, 7512, 7538, -32768, 32767, 10000])
        for bad in (f.AnchorB13(anchor.temperature[:-1], anchor.valid),
                    f.AnchorB13(anchor.temperature, anchor.valid[:, :-1])):
            with self.assertRaisesRegex(ValueError, "B13"):
                f.describe_with_diag([eye()], anchor_b13=bad)

    def test_high_vza_gray_eye_and_only_latest_uses_b13(self):
        # B16 眼墙 211 K，双通道温差 15 K，只有 B13 能补足闭合证据。
        crop, anchor = gray_eye()
        self.assertTrue(f.warm_core_geo(crop).sealed_anchor)
        d = f.warm_core_geo(crop, anchor)
        self.assertFalse(d.sealed_anchor)
        self.assertEqual((d.wc_x, d.wc_y), (260., 250.))
        history, _ = gray_eye(minute=-10)
        with patch.object(f, "warm_core_geo", wraps=f.warm_core_geo) as center:
            f.describe_with_diag([crop, history], anchor_b13=anchor)
            self.assertEqual(center.call_count, 2)
            self.assertIs(center.call_args_list[0].args[0], history)
            self.assertIsNone(center.call_args_list[0].args[1])
            self.assertIs(center.call_args_list[1].args[1], anchor)
        anchor.valid.fill(0)
        self.assertTrue(f.warm_core_geo(crop, anchor).sealed_anchor)

    def test_four_band_relative_fallback(self):
        crop, anchor = gray_eye(wall=205.)
        anchor.valid.fill(0)
        self.assertTrue(f.warm_core_geo(crop, anchor).sealed_anchor)
        d = f.warm_core_geo(crop)
        self.assertFalse(d.sealed_anchor)
        self.assertEqual((d.wc_x, d.wc_y), (260., 250.))
        crop.temperature[2].fill(7149)
        self.assertIsNone(f.capture_eye(crop))

    def test_row_major_fractional_search_and_b13_merit(self):
        crop = eye(radius=0)
        crop.x, crop.y = 250.25, 250.75
        crop.temperature.fill(5500)
        for x, y in ((251, 223), (240, 250), (250, 222), (278, 251)):
            crop.temperature[:, y, x] = 10000
        self.assertEqual(f.capture_eye(crop), (251, 223))
        ir = np.full((500, 500), 205.)
        ir[251, 278] = 280.
        self.assertEqual(f.capture_eye(crop, f.AnchorB13.from_kelvin(ir)), (278, 251))

    def test_annular_b13_wall_requires_warm_inner_ring(self):
        crop = eye(radius=0, wall=215)
        crop.temperature[:, 250, 260] = 10000
        y, x = np.ogrid[:500, :500]
        r = np.hypot(x - 260, y - 250)
        ir = np.where(r <= 25, 255., 213.)
        self.assertIsNone(f.capture_eye(crop))
        self.assertEqual(f.capture_eye(crop, f.AnchorB13.from_kelvin(ir)), (260, 250))
        ir[(r >= 13) & (r <= 23)] = 225.
        self.assertIsNone(f.capture_eye(crop, f.AnchorB13.from_kelvin(ir)))

    def test_giant_area_threshold_and_truncated_weights(self):
        crop = eye(250, radius=0)
        crop.temperature[:, 240:261, 240:261] = 10500
        crop.temperature[:, 250, 250] = 13000
        crop.temperature[:, 245:256, 261] = 10500
        with patch.object(f, "warm_contrast", wraps=f.warm_contrast) as contrast:
            f.warm_core_geo(crop)  # 21×21 + 11 = 452
            contrast.assert_called_once()
            contrast.reset_mock()
            crop.temperature[:, 256, 261] = 9500  # 第 453 点仅高出阈值 2.5 K
            d = f.warm_core_geo(crop)
            contrast.assert_not_called()
        total = 452 * 6 + 2.5
        self.assertFalse(d.sealed_anchor)
        self.assertEqual(d.wc_x, 250 + 11 * (11 * 6 + 2.5) / total)
        self.assertEqual(d.wc_y, 250 + 6 * 2.5 / total)

    def test_pinhole_subpixel_continuity(self):
        y, x = np.ogrid[:500, :500]
        crop = eye()
        estimates = []
        for shift in (.2, .4, .49, .5, .51, .6, .8):
            r2 = (x - 260 - shift)**2 + (y - 250)**2
            crop.temperature[:] = np.rint(5500 + 7300 * np.exp(-r2 / 4.5))
            d = f.warm_core_geo(crop)
            self.assertAlmostEqual(d.wc_x, 260 + shift, delta=.01)
            self.assertEqual(d.wc_y, 250.)
            estimates.append(d.wc_x)
        self.assertTrue(np.all(np.diff(estimates) > 0))
        self.assertEqual(f._delta(0., 1e-7, 1e-7), 0.)
        self.assertEqual(f._delta(0., 1., 1e-13), 0.)
        self.assertEqual(f._delta(0., 2., 3.), .5)
        self.assertEqual(f._delta(3., 2., 0.), -.5)

    def test_gray_eye_mirror(self):
        crop, anchor = gray_eye(y=247.5)
        flipped = f.AnchorB13(anchor.temperature[::-1], anchor.valid[::-1])
        north = f.warm_core_geo(crop, anchor)
        south = f.warm_core_geo(crop.mirrored(), flipped)
        self.assertFalse(north.sealed_anchor or south.sealed_anchor)
        self.assertEqual(north.wc_y, 247.5)
        self.assertEqual((south.wc_x, south.wc_y), (north.wc_x, 499. - north.wc_y))

    def test_six_frame_reopen_and_independent_donors(self):
        for first, age, peak, supported in ((254, 35, 217.5, True), (None, 35, 217.5, False),
                                            (253, 35, 217.5, False), (254, 36, 217.5, False),
                                            (254, 35, 217.49, False)):
            crop, anchor = gray_eye(peak, wall=205.)
            frames = [eye(radius=-1, minute=t) for t in (-120, -90, -60, -age, -10)]
            if first is not None:
                frames[1] = eye(first, minute=-90)
            frames[3] = eye(minute=-age)
            for ir in (anchor, None):
                with self.subTest(first=first, age=age, peak=peak, b13=ir is not None):
                    _, ds = f.describe_with_diag([crop, *frames], anchor_b13=ir)
                    self.assertEqual(ds[-1].sealed_anchor, not supported)
                    self.assertEqual(ds[-1].wc_x, 260. if supported else 250.)
                    self.assertEqual(ds[-2].sealed_anchor, not supported)

    def test_b13_peak_fallback_and_no_reopened_donor(self):
        # 单像素双通道峰不足 3 K，使用 B13 的抛物线顶点。
        crop = eye(radius=0)
        crop.temperature[:, 250, 260] = 6800
        ir = np.full((500, 500), 205.)
        ir[250, 260:263] = [224., 228., 227.]
        frames = [eye(254, minute=-60), eye(radius=-1, minute=-45), eye(minute=-30),
                  eye(radius=-1, minute=-5), crop]
        _, ds = f.describe_with_diag(frames, anchor_b13=f.AnchorB13.from_kelvin(ir))
        self.assertFalse(ds[-1].sealed_anchor)
        self.assertEqual((ds[-1].wc_x, ds[-1].wc_y), (261.3, 250.))
        self.assertEqual(ds[1].wc_x, 260.)  # 等时差取较晚帧
        self.assertEqual(ds[-2].wc_x, 260.)  # 重开的末帧不能提供位移

    def test_subpixel_reopen_and_history_search_radii(self):
        y, x = np.ogrid[:500, :500]
        anchor = f.AnchorB13.from_kelvin(np.where((x - 260)**2 + (y - 250)**2 <= 9, 230., 205.))
        for shift in (3.2, 4.2):
            crop = eye()
            bump = np.exp(-((x - 260 - shift)**2 + (y - 250)**2) / 12.5)
            crop.temperature[3] = np.rint(5500 + 1300 * bump)
            crop.temperature[2] = np.rint(5500 + 2150 * bump)
            self.assertTrue(f.warm_core_geo(crop, anchor).sealed_anchor)
            _, history = f.describe_with_diag([crop, eye(minute=10)])
            self.assertAlmostEqual(history[0].wc_x, 260 + shift, delta=.01)
            _, ds = f.describe_with_diag([eye(minute=-30), eye(minute=-10), crop], anchor_b13=anchor)
            self.assertEqual(ds[-1].sealed_anchor, shift == 4.2)
            if shift == 3.2:
                self.assertEqual(ds[-1].wc_x, history[0].wc_x)

    def test_shear_gap_and_cdo_stay_sealed_even_with_donors(self):
        gap = eye()
        gap.temperature[:, :, 261:] = 13000
        for crop in (gap, eye(radius=-1)):
            ir = f.AnchorB13.from_kelvin(crop.temperature[3] * .01 + 150.)
            for anchor in (ir, None):
                _, ds = f.describe_with_diag([eye(minute=-30), eye(minute=-10), crop],
                                             anchor_b13=anchor)
                self.assertTrue(ds[-1].sealed_anchor)
                self.assertEqual((ds[-1].wc_x, ds[-1].wc_y, ds[-1].offset_km), (250., 250., 0.))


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
