"""Numerical checks for local folds, missing taps and contour seams."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.geometry import (
        cell_bounds, limit_grid_step, radial_clearance, visible_taps,
    )


def identity(h, w):
    return np.indices((h, w), dtype=float)[::-1].transpose(1, 2, 0)


@unittest.skipIf(np is None, "Install NumPy for geometry tests")
class GeometryTests(unittest.TestCase):
    def test_corner_fold_despite_positive_center(self):
        a = identity(2, 2)
        a[1, 1] = [.25, .25]
        low, high = cell_bounds(a)
        self.assertEqual(low.item(), -.5)
        self.assertEqual(high.item(), 1.)
        self.assertGreater((low+high).item()/2, 0)

    def test_path_can_collapse_between_valid_endpoints(self):
        a = identity(3, 4)
        b = -a
        self.assertEqual(cell_bounds(b)[0].min(), 1.)
        limited, fraction = limit_grid_step(a, b, floor=.2)
        self.assertEqual(fraction, .25)
        np.testing.assert_allclose(limited, a*.5)

    def test_off_center_time_minimum(self):
        a = identity(3, 4)
        b = -3*a
        # Endpoints and midpoint are safe, but the path collapses at .25.
        self.assertGreater(cell_bounds(.5*(a+b))[0].min(), .1)
        _, fraction = limit_grid_step(a, b, floor=.1)
        self.assertEqual(fraction, .125)

    def test_fixed_nodes_and_full_translation(self):
        a = identity(4, 6)
        b = a+[4, 0]
        out, f = limit_grid_step(a, b, floor=.5)
        self.assertEqual(f, 1.)
        np.testing.assert_equal(out, b)
        fixed = a[..., 0] >= 3
        out, f = limit_grid_step(a, b, floor=.5, fixed=fixed)
        self.assertEqual(f, .125)
        np.testing.assert_equal(out[fixed], a[fixed])
        self.assertGreaterEqual(cell_bounds(out)[0].min(), .5)
        np.testing.assert_equal(b, identity(4, 6)+[4, 0])

    def test_no_positive_step(self):
        a = identity(2, 2)
        out, f = limit_grid_step(a, a*.5, floor=1.)
        self.assertEqual(f, 0.)
        np.testing.assert_equal(out, a)

    def test_one_hidden_tap(self):
        grid = identity(2, 2)
        grid[0, 0] = [.5, .5]
        hidden = np.array([[False, False], [False, True]])
        weight, center, ok = visible_taps(grid, occluded=hidden)
        self.assertEqual(weight[0, 0], .75)
        np.testing.assert_allclose(center[0, 0], [1/3, 1/3])
        self.assertFalse(ok[1, 1])
        np.testing.assert_equal(center[1, 1], [1, 1])

    def test_protected_and_nearly_empty(self):
        g = identity(1, 5)
        g[0, 0] = [1-1e-12, 0]
        g[0, 4] = [6, 0]
        masks = np.eye(5, dtype=bool)
        weight, center, ok = visible_taps(g, occluded=masks[1:2],
                                          fixed=masks[2:3], front=~masks[3:4])
        self.assertFalse(ok.any())
        self.assertTrue(0 < weight[0, 0] < 1e-10)
        np.testing.assert_equal(weight[0, 1:], 0.)
        np.testing.assert_equal(center, identity(1, 5))

    def test_seam_and_center(self):
        points = [[-4, 0], [0, -2], [0, 6], [0, 0]]
        offset = radial_clearance(points, [0, 0], [-90, 90], [2, 6])
        np.testing.assert_allclose(offset, [0, 0, 0, -4])
        self.assertAlmostEqual(radial_clearance([5, 0], [0, 0], [90, 270], [6, 2]), 1)

    def test_invalid_inputs(self):
        a = identity(2, 2)
        for b in (a[0], a[:1], a[..., 0], a+np.inf):
            with self.assertRaises(ValueError):
                cell_bounds(b)
        for b, floor in ((-a*[1, -1], .1), (a, 0), (a, 2)):
            with self.assertRaises(ValueError):
                limit_grid_step(b, a, floor=floor)
        for angle, r in (([0, 360], [1, 1]), ([30, 0], [1, 1]), ([0, 10], [1, 0])):
            with self.assertRaises(ValueError):
                radial_clearance(a, [0, 0], angle, r)
        with self.assertRaises(ValueError):
            visible_taps(a, fixed=a[..., 0])

