"""Regression checks for localized corrections, masks and motion."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.localization import (
        anchored_residual, midpoint_residual, polygon_coverage, spill_delta,
    )


@unittest.skipIf(np is None, "requires NumPy")
class LocalizationTests(unittest.TestCase):
    def test_spill_threshold_cap_and_protection(self):
        a = np.array([[[2, -3, .5, 1, 8, 90]], [[0, 5, 0, 0, 1, 3]]])
        x = np.arange(6)[None]
        d, fraction, v = spill_delta(a, ((x == 0) | (x == 5))*1., (x > 0)*1.,
                                    allowance=.25, limit=.5, floor=.1, fixed=x == 5)
        np.testing.assert_array_equal(v, [2, 0])
        np.testing.assert_array_equal(fraction, [[0, 0, 0, .25, .5, 0]])
        np.testing.assert_array_equal(d[0], -2*fraction)
        np.testing.assert_array_equal(d[1], 0)

    def test_weak_reference(self):
        a = np.array([[[.01, 1.]]])
        args = dict(allowance=.1, limit=.5, floor=1)
        delta, _, _ = spill_delta(a, [[1, 0]], [[0, 1]], **args)
        self.assertFalse(delta.any())
        with self.assertRaises(ValueError):
            spill_delta(a, [[1, 0]], [[0, 1]], fixed=a[0] < 1, **args)

    def test_anchored_clipping_and_drift(self):
        a = np.array([[[1., 5, 0, 100]]])
        mask = np.array([[.75, .25, 0, 1]])
        for shift in [0., 1.]:
            d, bias = anchored_residual(a, a+shift, mask, [[1, .5, 1, 1]],
                                        limit=1.5, fixed=a[0] > 10)
            np.testing.assert_array_equal(bias, [2])
            np.testing.assert_array_equal(d, [[[-1+shift, .75, max(-1.5, shift-2), 0]]])
        with self.assertRaises(ValueError):
            anchored_residual(a, a[:, :, :1], mask, mask, limit=1)

    def test_polygon_square_and_corners(self):
        y, x = np.indices((7, 7))
        p = [[1, 1], [5, 1], [5, 5], [1, 5]]
        m = polygon_coverage(x, y, p, width=4)
        np.testing.assert_allclose(m[3], [.25, .5, .75, 1, .75, .5, .25])
        self.assertAlmostEqual(m[0, 0], .5-np.sqrt(2)/4)
        np.testing.assert_allclose(polygon_coverage(x, y, p[::-1], width=4), m)
        np.testing.assert_allclose(polygon_coverage(x, y, p+[p[0]], width=4), m)

    def test_polygon_concavity_and_boundary(self):
        y, x = np.indices((9, 9))
        p = [[1, 1], [7, 1], [7, 3], [3, 3], [3, 7], [1, 7]]
        m = polygon_coverage(x, y, p, width=1, boundary=.7, fixed=x == 2)
        self.assertEqual(m[5, 5], 0)
        self.assertEqual(m[2, 5], 1)
        self.assertEqual(m[3, 3], .7)
        self.assertFalse(m[:, 2].any())

    def test_contour_crosses_canvas_edge(self):
        y, x = np.indices((6, 10))
        p = [(1, 2), (7, 2), (8, 9), (2, 9)]
        m = polygon_coverage(x, y, p, width=2)
        self.assertEqual(m[-1, 4], 1)
        self.assertEqual(m[-1, 0], 0)
        self.assertEqual(m[0, 4], 0)

    def test_bad_contours(self):
        y, x = np.indices((4, 4))
        for p in [[[0, 0], [1, 1]], [[0, 0], [1, 1], [2, 2]],
                  [[0, 0], [1, 2], [1, 2], [0, 3]]]:
            with self.assertRaises(ValueError):
                polygon_coverage(x, y, p, width=1)

    def test_translation_of_linear_field(self):
        y, x = np.indices((6, 8))
        a = (4*x-2*y)[None]
        flow = np.broadcast_to([.5, -.25], (6, 8, 2))
        d = midpoint_residual(a, a-2.5, flow, damping=0)
        np.testing.assert_array_equal(d[:, 1:-1, 1:-1], 0)
        self.assertEqual(d[0, 0, 0], -1.25)

    def test_damping_and_single_axis(self):
        a = np.array([[[0., 3., 0.]]])
        flow = np.zeros((1, 3, 2))
        np.testing.assert_allclose(midpoint_residual(a, a, flow, damping=.5),
                                   [[[-.75, 1, -.75]]])
        with self.assertRaises(ValueError):
            midpoint_residual(a, a, flow, damping=-1)

    def test_motion_exclusions(self):
        rng = np.random.default_rng(85)
        a, b = rng.normal(size=(2, 3, 6, 7))
        mask = a[0] < 0
        v = rng.normal(size=(6, 7, 2))
        kw = dict(damping=rng.random((6, 7)), excluded=mask)
        d = midpoint_residual(a, b, v, **kw)
        self.assertFalse(d[:, mask].any())
        a[:, mask] = 1e7
        b[:, mask] = -1e8
        np.testing.assert_array_equal(midpoint_residual(a, b, v, **kw), d)

