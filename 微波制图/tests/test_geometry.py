from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microwave_hd import Swath, draw_native_blocks, native_samples, tangent


class GeometryTests(unittest.TestCase):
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
