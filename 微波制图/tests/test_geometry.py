from pathlib import Path
import platform
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microwave_hd import (LOW_PALETTES, LOW_RANGES, NATIVE_RANGE, Swath, add_native_labels, degree_label,
                          color37_pixels, color37_rgb, color37_sigma_km, project_scene,
                          draw_scan_cells, scan_cells, smooth_scan_tb,
                          draw_geo_grid, draw_native_blocks, native_colors, native_extent,
                          native_samples, tangent, tick_degrees)


class GeometryTests(unittest.TestCase):
    def test_color37_formula(self):
        colors = color37_rgb([215, 278, 262, 220], [165, 270, 255, 215])
        self.assertEqual(colors.dtype, np.uint8)
        # PCT(215, 165) = 274 K, so red is 0.30 rather than zero.
        np.testing.assert_array_equal(colors, [[76, 100, 0], [0, 215, 177],
                                               [124, 186, 147], [255, 109, 69]])

    def test_color37_smooths_temperature_before_clipping(self):
        pairs = np.array([[215., 165.], [220., 215.]])
        owner = np.array([[-1, 0, 1, -1], [-1, -1, 0, -1]])
        y, x = np.nonzero(owner >= 0)
        for sigma, background in ((1., [232, 236, 242]), (None, [255, 255, 255])):
            rgb = color37_pixels(pairs, owner, sigma)
            self.assertTrue((rgb[owner < 0] == background).all())
            for row, col in zip(y, x):
                expected = pairs[owner[row, col]]
                if sigma:
                    weights = np.exp(-.5*((y-row)**2 + (x-col)**2))
                    expected = np.average(pairs[owner[y, x]], axis=0, weights=weights)
                np.testing.assert_array_equal(rgb[row, col], color37_rgb(*expected))

    def test_color37_shared_mask_gap_and_spacing(self):
        lon, lat = np.meshgrid(np.arange(4)*.1, [-.1, np.nan, .1])
        fields = dict(lat=lat, lon=lon, V=np.full_like(lat, 220.), H=np.full_like(lat, 215.),
                      valid=np.ones_like(lat, dtype=bool))
        fields["V"][0, 0], fields["H"][0, 1], fields["valid"][0, 2] = np.nan, np.nan, False
        swaths, _, _ = project_scene({"A": fields}, None, (0., 0.), "COLOR", .818)
        self.assertEqual(swaths[0].tb.shape, (3, 4))
        values, owner = draw_scan_cells(swaths, (100, 100), (200, 200))
        np.testing.assert_array_equal(values, [[220., 215.]]*5)
        self.assertTrue((owner[100] == -1).all())
        self.assertAlmostEqual(color37_sigma_km(swaths), 11.12*.45, places=2)
        for gap, sigma in ((4, 3.5), (29, 12.), (31, 4.5)):
            x = np.array([[0., gap]])
            s = Swath(x, x*0, x+200, "", x+180)
            self.assertEqual(color37_sigma_km([s]), sigma)

    def test_scan_cells_match_per_cell_rasterizer(self):
        size = w, h = 111, 95
        extent = native_extent(81, size)
        u, v = np.meshgrid(np.arange(-40., 41., 6.), np.arange(-30., 31., 8.))
        x, y = u + .15*v, v + .004*u**2
        tb = 200. + u
        tb[2, 4] = np.nan
        swaths = [Swath(x, y, tb, "A"), Swath(x[:, ::-1]+2, y[:, ::-1]-3, tb, "B"),
                  Swath(x, y, tb+10, "tie"),
                  Swath(np.array([[0., 42.]]), np.array([[0., 0.]]), np.array([[99., 100.]]), "isolated")]
        centers, expected, corners = (np.concatenate(parts) for parts in
                                      zip(*(scan_cells(s, extent) for s in swaths)))
        step = extent[0] / w
        xs = (np.arange(w) + .5 - w/2)*step
        ys = (np.arange(h) + .5 - h/2)*step
        owner = np.full((h, w), -1)
        best = np.full((h, w), np.inf)
        for idx, ((x, y), quad) in enumerate(zip(centers, corners)):
            quad = centers[idx] + 1.01*(quad - centers[idx])
            left, bottom = quad.min(axis=0)
            right, top = quad.max(axis=0)
            if left == right and bottom == top:
                col, row = int(np.floor(w/2 + x/step)), int(np.floor(h/2 - y/step))
                if 0 <= col < w and 0 <= row < h:
                    distance = (xs[col]-x)**2 + (ys[row]+y)**2
                    if distance < best[row, col]:
                        best[row, col], owner[row, col] = distance, idx
                continue
            a, b = np.searchsorted(xs, (left, right))
            c, d = np.searchsorted(ys, (-top, -bottom))
            px, py = xs[None, a:b], -ys[c:d, None]
            edges = np.roll(quad, -1, axis=0) - quad
            cross = (edges[:, 0, None, None]*(py-quad[:, 1, None, None])
                     - edges[:, 1, None, None]*(px-quad[:, 0, None, None]))
            inside = (cross >= 0).all(axis=0) | (cross <= 0).all(axis=0)
            distance = (px-x)**2 + (py-y)**2
            section = best[c:d, a:b]
            better = inside & (distance < section)
            section[better] = distance[better]
            owner[c:d, a:b][better] = idx
        values, actual = draw_scan_cells(swaths, extent, size)
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(actual, owner)
        self.assertEqual(values[actual[h//2, w//2]], 99)

    def test_wide_dual_scan_full_coverage_and_speed(self):
        size = (990, 860)
        extent = native_extent(1200, size)
        u, v = np.meshgrid(np.arange(-640., 641., 5.), np.arange(-700., 701., 10.))
        swaths = [Swath(u, v + .00036*u**2 + offset, 220 + u/50, horn)
                  for horn, offset in (("A", 0), ("B", 5))]
        times = []
        for _ in range(3):
            start = perf_counter()
            values, owner = draw_scan_cells(swaths, extent, size)
            times.append(perf_counter() - start)
            self.assertGreater(len(values), 50000)
            self.assertTrue((owner >= 0).all())
        if sys.platform == "darwin" and platform.machine() == "arm64":
            self.assertLess(min(times), .3)

    def test_mask_normalization_and_zero_spill(self):
        owner = np.full((9, 11), -1)
        owner[:7, :8] = 0
        owner[3, 3] = -1
        owner[2, 4] = 1
        covered = owner >= 0
        # The kernel exceeds both dimensions. Edges and the hole must stay exact.
        constant = smooth_scan_tb(np.array([210., 210.]), owner, 3.)
        np.testing.assert_allclose(constant[covered], 210.)
        np.testing.assert_array_equal(constant[~covered], 0.)
        result = smooth_scan_tb(np.array([200., 250.]), owner, 1.)
        np.testing.assert_array_equal(result[~covered], 0.)
        y, x = np.indices(owner.shape)
        for i, j in zip(*np.nonzero(covered)):
            valid = covered & (abs(y-i) <= 3) & (abs(x-j) <= 3)
            weights = np.exp(-.5*((y-i)**2 + (x-j)**2))*valid
            self.assertAlmostEqual(result[i, j], 200 + 50*weights[2, 4]/weights.sum())

    def test_low_curved_cells_gap_and_quality_hole(self):
        u, v = np.meshgrid(np.arange(-40., 41., 8.), [-40., -30., -20., -10., 0., 10., 50., 60.])
        x, y = u+.2*v, v+.003*u**2
        tb = np.full_like(x, 180.)
        tb[2, 5] = np.nan
        values, owner = draw_scan_cells([Swath(x, y, tb, "")], (140, 140), (700, 700))
        self.assertEqual(len(values), tb.size-1)
        axis = (np.arange(700)+.5)*.2-70
        px, py = np.meshgrid(axis, -axis)
        interior = (abs(px) < 28) & (py >= -11) & (py <= 9)
        self.assertTrue(np.all(owner[interior] >= 0))
        self.assertTrue(np.all(owner[(py > 22) & (py < 43)] < 0))
        self.assertTrue(np.all(owner[(abs(px+4) < 2) & (abs(py+20) < 2)] < 0))
        self.assertTrue(np.all(owner[abs(px) > 60] < 0))

    def test_low_cell_overlaps_use_nearest_center(self):
        x, y = np.meshgrid([-5., 5.], [-5., 5.])
        swath = Swath(x, y, x+200, "")
        values, owner = draw_scan_cells([swath], (20, 20), (1000, 1000))
        np.testing.assert_array_equal(values[owner[250, 498:502]], [195, 195, 205, 205])

    def test_low_palette_breaks(self):
        for band, temperatures, colors in (
            (10, [100, 115, 159.99, 160, 184.99, 185, 202.99, 203, 234.99, 235, 265, 290, 315],
             [(0, 0, 168), (0, 0, 168), (0, 210, 253), (1, 202, 0), (127, 224, 0), (255, 253, 0),
              (255, 240, 0), (254, 2, 1), (166, 92, 22), (171, 105, 211), (252, 252, 252),
              (135, 152, 182), (5, 21, 55)]),
            (37, [125, 150, 180, 195, 210, 220, 230, 240, 260, 279.99, 280, 300],
             [(253, 254, 232), (205, 139, 190), (147, 1, 144), (7, 124, 255), (56, 182, 254),
              (117, 249, 249), (116, 255, 136), (255, 253, 118), (253, 125, 2), (128, 4, 4),
              (195, 195, 195), (0, 0, 0)]),
        ):
            np.testing.assert_array_equal(native_colors(temperatures, LOW_RANGES[band], LOW_PALETTES[band]), colors)

    def test_tangent_points_forward_with_either_neighbor_missing(self):
        x = np.array([[np.nan, 0.0, 3.0, np.nan]])
        y = np.array([[np.nan, 0.0, 4.0, np.nan]])

        tx, ty = tangent(x, y)

        np.testing.assert_allclose(tx[0, 1:3], [0.6, 0.6])
        np.testing.assert_allclose(ty[0, 1:3], [0.8, 0.8])

    def test_spacing_matched_tile_keeps_short_side_at_right_scan_gap(self):
        swath = Swath(np.array([[-6.0, 0.0, np.nan]]),
                      np.array([[0.0, 0.0, np.nan]]),
                      np.array([[240.0, 250.0, np.nan]]), "A")
        samples = native_samples(swath, width=20, spacing_matched=True)
        np.testing.assert_allclose(samples[1, -2:], [3.0, 1.5])

        owner = draw_native_blocks(samples, width=20, size=20)
        x_centers = np.arange(20) - 9.5

        np.testing.assert_array_equal(x_centers[owner[10] == 1], [-2.5, -1.5, -0.5, 0.5])

    def test_spacing_matched_arc_has_no_internal_gaps(self):
        angles = np.linspace(-0.6, 0.6, 7)[None, :]
        swath = Swath(20 * np.cos(angles), 20 * np.sin(angles),
                      np.full_like(angles, 210), "A")
        samples = native_samples(swath, width=48, spacing_matched=True)
        self.assertEqual((samples[0, -2], samples[-1, -1]), (1.5, 1.5))
        owner = draw_native_blocks(samples, width=48, size=480)

        # Stay inside the 5 km beam and away from the two open ends of the arc.
        axis = (np.arange(480) + 0.5) * 0.1 - 24
        x, y = np.meshgrid(axis, -axis)
        interior = (abs(np.hypot(x, y) - 20) < 2) & (abs(np.arctan2(y, x)) < 0.4)
        self.assertEqual(np.count_nonzero(owner[interior] < 0), 0)

    def test_rectangular_footprints_keep_equal_pixel_scale(self):
        size = (990, 860)
        extent = native_extent(99, size)
        np.testing.assert_allclose(extent, (99, 86))
        # Identical 5 km sides, at the center and 20 km east and north.
        samples = np.array([[x, y, 1, 0, 210, 2.5, 2.5]
                            for x, y in ((0, 0), (20, 0), (0, 20))])
        owner = draw_native_blocks(samples, extent, size)
        self.assertEqual(owner.shape, (860, 990))
        for idx, (cx, cy) in enumerate(((495, 430), (695, 430), (495, 230))):
            rows, cols = np.where(owner == idx)
            self.assertEqual((np.ptp(cols) + 1, np.ptp(rows) + 1), (50, 50))
            self.assertEqual((cols.mean() + 0.5, rows.mean() + 0.5), (cx, cy))
        np.testing.assert_array_equal(owner, draw_native_blocks(samples, 99, size))
        with self.assertRaises(ValueError):
            draw_native_blocks(samples, (99, 99), size)

    def test_rectangular_crop_keeps_margin_and_square_compatibility(self):
        x, y = np.meshgrid([0., 4.], [0., 88., 98.])
        swath = Swath(x, y, np.full_like(x, 210), "A")
        square = native_samples(swath, 198, True, size=990)
        rectangle = native_samples(swath, 198, True, size=(990, 860))
        self.assertEqual(len(square), 6)
        np.testing.assert_array_equal(rectangle[:, 1], [0, 0, 88, 88])
        np.testing.assert_array_equal(rectangle, native_samples(swath, (198, 172), True))

    def test_decimal_degrees_and_wrapped_longitudes(self):
        for value, longitude, label in ((16.2, False, "16.2°N"), (17, False, "17°N"),
                                        (-7.25, False, "7.25°S"), (150.4, True, "150.4°E"),
                                        (181.2, True, "178.8°W"), (-1e-8, True, "0°")):
            self.assertEqual(degree_label(value, longitude), label)
        for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5):
            np.testing.assert_allclose(tick_degrees(20, step * 3), 20 + np.arange(-3, 4) * step)

    def test_rectangular_grid_dashes_and_edges(self):
        plot = Image.new("RGB", (990, 860), "white")
        ticks = draw_geo_grid(plot, 198, (0, 0))
        self.assertIn((True, 495, "0°"), ticks)
        self.assertIn((False, 430, "0°"), ticks)
        self.assertTrue(all(0 < pos < (990 if lon else 860) for lon, pos, _ in ticks))
        # Away from intersections, each 10 px period has six grey pixels.
        for line in (np.asarray(plot)[430, :100], np.asarray(plot)[:100, 495]):
            self.assertTrue(np.all(line[:, 0] == line[:, 1]))
            self.assertTrue(100 < line.min() < 255)
            np.testing.assert_array_equal((line[:, 0] < 255).reshape(10, 10).sum(axis=1), 6)

    def test_integer_labels_and_luma_boundary(self):
        samples = np.array([[-5, 0, 1, 0, 164.6, 2, 2], [0, 0, 1, 0, 225, 2, 2],
                            [5, 0, 1, 0, 225.1, 2, 2], [-5, 4, 1, 0, 211, 2, 2]])
        colors = np.array([[64] * 3, [65] * 3, [250] * 3, [254, 8, 4]])
        plot = Image.new("RGB", (200, 120))
        owner = draw_native_blocks(samples, 20, plot.size)
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as draw:
            count = add_native_labels(plot, owner, samples, (20, 12), colors, 225)
        self.assertEqual(count, 3)
        self.assertEqual([(call.args[1], call.args[2], call.kwargs["fill"]) for call in draw.call_args_list],
                         [((50, 60), "165", "#ffffff"), ((50, 20), "211", "#101014"),
                          ((100, 60), "225", "#101014")])

    def test_dense_scan_arcs_keep_every_label(self):
        x = np.arange(-12, 13)[None, :] * 4.4
        swath = Swath(x, 0.002 * x**2 + 0.15 * x, np.full_like(x, 210.4), "A")
        for width in (150, 200):
            with self.subTest(width=width):
                plot = Image.new("RGB", (990, 860))
                samples = native_samples(swath, width, True, size=plot.size)
                owner = draw_native_blocks(samples, width, plot.size)
                colors = native_colors(samples[:, 4], NATIVE_RANGE)
                self.assertEqual(add_native_labels(plot, owner, samples, width, colors, 225), x.size)

    def test_warm_end_gradient(self):
        colors = native_colors([280, 300, 320], NATIVE_RANGE)
        np.testing.assert_array_equal(colors[[0, 2]], [[15, 16, 184], [8, 10, 118]])
        self.assertTrue(np.all(colors[:-1] > colors[1:]))
