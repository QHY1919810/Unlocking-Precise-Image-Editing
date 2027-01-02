"""Offline checks for source-calibrated color operators."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.chromatic import (
        accent_loss, fit_color_response, palette_coordinate, tint_projection,
    )


@unittest.skipIf(np is None, "Install NumPy for color tests")
class ChromaticTests(unittest.TestCase):
    def test_palette_perpendicular_error_and_overshoot(self):
        x = np.array([[[-1., 0., .5, 1., 2.]], [[0., 1., 3., 1., 1.]]])
        t, soft, error = palette_coordinate(x, [0, 1], [1, 1], min_distance=.1)
        np.testing.assert_allclose(t, x[0])
        np.testing.assert_allclose(soft, [[0, 0, .5, 1, 1]])
        np.testing.assert_allclose(error, [[1, 0, 2, 0, 0]])
        reverse = palette_coordinate(x, [1, 1], [0, 1], min_distance=.1)
        np.testing.assert_allclose(reverse[1], 1-soft)

    def test_palette_bad_endpoints(self):
        for a, b in (([0], [1]), ([0, 0], [.01, 0]), ([1, 2], [1, 2])):
            with self.assertRaises(ValueError):
                palette_coordinate(np.ones((2, 2, 2)), a, b, min_distance=.1)

    def test_ridge_and_mask(self):
        x = np.array([[[-1, 1, -1, 1, 99]], [[-1, -1, 1, 1, 43]]])
        y = (3*x[:1] - 2*x[1:]) + 11
        y[0, 0, -1] = -200
        m = np.array([[1., 1., 1., 1., 0.]])
        args = dict(ridge=.5, min_spread=.1)
        fit, s = fit_color_response(x, y, m, **args)
        np.testing.assert_allclose(s, 1)
        np.testing.assert_allclose(fit, [[2., -4/3]])
        other, _ = fit_color_response(x+5, y-9, m*.2, **args)
        np.testing.assert_allclose(other, fit)

    def test_reject_unsupported_color_axes(self):
        x = np.arange(12.).reshape(2, 2, 3)
        m = np.ones((2, 3))
        for bad in (m, m*0, m*(x[0] < 2)):
            with self.assertRaises(ValueError):
                fit_color_response(x, x, bad, ridge=1, min_spread=1e-8)

    def test_tints_exclude_light(self):
        v = np.array([[[4., 5.]], [[3., 10.]], [[-2., -1.]]])
        result, density = tint_projection(v, [[1, 0]], [1, 0, 0], [[2, 1, 0]],
                                          radius=1, min_density=1)
        np.testing.assert_allclose(density, .5)
        np.testing.assert_allclose(result, [[[0, 0]], [[1.5, 0]], [[0, 0]]], atol=1e-14)

    def test_tint_basis_invariance(self):
        v = np.random.default_rng(7).normal(size=(4, 4, 5))
        m = np.ones((4, 5))
        light = [1, 1, 1, 0]
        axes = np.array([[0, 2, -1, 1], [1, -1, 1, 0]])
        args = dict(radius=0, min_density=.5)
        a, _ = tint_projection(v, m, light, axes, **args)
        b, _ = tint_projection(v, m, light, axes[::-1]+light, **args)
        np.testing.assert_allclose(a, b, atol=1e-14)
        np.testing.assert_allclose(a[:3].sum(0), 0., atol=1e-14)
        repeated, _ = tint_projection(a, m, light, axes, **args)
        np.testing.assert_allclose(repeated, a, atol=1e-14)

    def test_bad_tints(self):
        x = np.ones((3, 2, 2))
        for rows in ([[1, 0, 0]], [[0, 0, 0]], [[0, 1, 0], [0, 1, 1e-12]]):
            with self.assertRaises(ValueError):
                tint_projection(x, x[0], [1, 0, 0], rows, radius=1, min_density=.3)
        with self.assertRaises(ValueError):
            tint_projection(x, x[0], [1, 0, 0], [[0, 1, 0]], radius=True, min_density=.3)

    def test_accent_shift_and_protection(self):
        a = np.zeros((2, 1, 2))
        b = np.array([[[1., 50.]], [[-1., 87.]]])
        args = dict(axes=[[1, -1], [1, 1]], weights=[2, 1])
        cost, grad = accent_loss(a, b, [[2, -100]], [[1, 0]], **args)
        self.assertEqual(cost, 0.)
        np.testing.assert_array_equal(grad, 0.)
        cost, grad = accent_loss(a, b+1, [[2, -100]], [[1, 0]], **args)
        self.assertEqual(cost, 4.)
        np.testing.assert_array_equal(grad[:, 0, 1], 0.)

    def test_accent_gradient(self):
        a, b, v = np.random.default_rng(13).normal(size=(3, 3, 4, 5))
        m = np.abs(a[0]) % 1
        axes = [[1, 0, -1], [.2, .7, .1], [0, 1, -.3]]
        args = dict(axes=axes, weights=[2, .5, 1])
        _, grad = accent_loss(a, b, a[1], m, **args)
        eps = 1e-5
        plus, minus = (accent_loss(a, b+s*v, a[1], m, **args)[0] for s in (eps, -eps))
        self.assertAlmostEqual((plus-minus)/(2*eps), np.sum(v*grad), places=8)
        with self.assertRaises(ValueError):
            accent_loss(a, b, a[1], 0*m, **args)
        with self.assertRaises(ValueError):
            accent_loss(a, b, a[1], m, axes=axes, weights=[1, -1, 1])

