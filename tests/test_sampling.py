"""Checks for border extensions, donor profiles and robust costs."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.sampling import robust_loss, sample_border, section_profile


@unittest.skipIf(np is None, "requires NumPy")
class SamplingTests(unittest.TestCase):
    def test_half_step_and_outside(self):
        a = np.array([[[0, 1, 1, 0]]])
        grid = np.array([[[-.5, 0], [1.5, 0], [3.5, 0], [1e20, -2]]])
        linear, ok = sample_border(a, grid, mode="linear")
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(linear, [[[0, 1, 0, 0]]])
        cubic, ok = sample_border(a, grid, mode="cubic")
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(cubic, [[[-.09375, 1.1875, -.09375, 0]]])

    def test_reject_negative_tap_but_ignore_zero_weight(self):
        y, x = np.indices((4, 6))
        a = (x+10*y)[None]
        grid = np.stack([x, y], -1).astype(float)
        grid[1, 1] = (2.25, 1.5)
        hidden = (x == 4) & (y == 3)
        lock = (x == 5)
        grid[lock] = 0
        cubic, ok = sample_border(a, grid, mode="cubic", fixed=lock, occluded=hidden)
        self.assertFalse(ok[1, 1])
        self.assertTrue(ok[2, 3])
        self.assertFalse(ok[lock | hidden].any())
        np.testing.assert_array_equal(cubic, a)
        linear, valid = sample_border(a, grid, mode="linear", fixed=lock, occluded=hidden)
        self.assertTrue(valid[1, 1])
        self.assertEqual(linear[0, 1, 1], 17.25)

    def test_constant_and_identity(self):
        y, x = np.indices((7, 8))
        a = np.stack([x, y])
        grid = np.stack([x, y], -1)
        for mode in ("linear", "cubic"):
            result, ok = sample_border(a, grid, mode=mode)
            np.testing.assert_array_equal(result, a)
            result, ok = sample_border(a*0+5, grid-1.37, mode=mode)
            np.testing.assert_allclose(result, 5)
            self.assertTrue(ok.all())

    def test_invalid_sampling(self):
        a = np.ones((1, 2, 3))
        xy = np.ones((2, 3, 2))
        for grid, mode in [(xy, "nearest"), (xy[:1], "cubic"), (xy*np.nan, "linear")]:
            with self.assertRaises(ValueError):
                sample_border(a, grid, mode=mode)

    def test_profile_and_clamped_endpoints(self):
        a = np.array([[[1, 2, 4], [3, 8, 10], [99, 7, 9]]])
        y, x = np.indices((3, 3))
        values, medians, n = section_profile(a, x, a[0] < 99, [0, 2],
                                             [[-2, 1, 3]], width=1, minimum=2)
        np.testing.assert_array_equal(medians, [[2, 9]])
        np.testing.assert_array_equal(n, [2, 3])
        np.testing.assert_array_equal(values, [[[2, 5.5, 9]]])

    def test_missing_and_invalid_bins(self):
        a = np.ones((2, 3, 4))
        y, x = np.indices((3, 4))
        for knots, width, minimum in [([0, 4], 1, 1), ([0, 2], 1, 4), ([2, 1], 1, 1),
                                      ([0, 2], 0, 1), ([0, 2], 1, True)]:
            with self.assertRaises(ValueError):
                section_profile(a, x, y >= 0, knots, x, width=width, minimum=minimum)

    def test_cost_gradient_and_protection(self):
        a = np.zeros((2, 3, 4))
        b = np.arange(24).reshape(a.shape)-7.
        w = np.linspace(0, 1, 12).reshape(3, 4)
        def evaluate(v):
            return robust_loss(a, v, w, scale=2, quadratic=.03)
        loss, g = evaluate(b)
        self.assertEqual(g[0, 0, 0], 0)
        self.assertAlmostEqual(loss, np.sum(w*(np.sqrt(b*b+4)-2+.03*b*b))/(2*w.sum()))
        direction = np.sin(b)
        eps = 1.e-5
        fd = (evaluate(b+eps*direction)[0]-evaluate(b-eps*direction)[0])/(2*eps)
        self.assertAlmostEqual(fd, np.sum(g*direction), places=8)

    def test_small_residual_and_tail(self):
        a = np.zeros((1, 1, 2))
        loss, g = robust_loss(a, [[[1e-12, 1e6]]], [[1, 0]], scale=1, quadratic=0)
        self.assertAlmostEqual(loss/1e-24, .5)
        _, g = robust_loss(a, [[[1e-12, 1e6]]], [[0, 1]], scale=1, quadratic=0)
        self.assertAlmostEqual(g[0, 0, 1], 1)

    def test_bad_cost_inputs(self):
        a = np.zeros((1, 1, 1))
        for scale, coeff, weight in [(0, 0, 1), (1, -1, 1), (1, 0, 0)]:
            with self.assertRaises(ValueError):
                robust_loss(a, a, [[weight]], scale=scale, quadratic=coeff)

