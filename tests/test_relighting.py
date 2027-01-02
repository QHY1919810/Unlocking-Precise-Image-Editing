"""Numerical checks for local relighting and protected sites."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.relighting import (
        line_cast_residual, multiband_loss, transition_delta,
    )


@unittest.skipIf(np is None, "requires NumPy")
class RelightingTests(unittest.TestCase):
    def test_transition_keeps_additive_mark(self):
        y, x = np.indices((3, 5))
        before = x/4
        after = np.minimum(1, before+.25)
        mark = (x == 2)*7
        a = (3+4*before+mark)[None]
        change, vector = transition_delta(a, (x == 0)*1., (x == 4)*1., before, after,
                                          np.ones_like(x), fixed=y == 0)
        np.testing.assert_array_equal(vector, [4])
        np.testing.assert_array_equal((a+change)[0, 1:], (3+4*after+mark)[1:])
        np.testing.assert_array_equal(change[:, 0], 0)

    def test_weighted_endpoints_and_empty_reference(self):
        a = np.array([[[1, 5, 9, 99]]])
        args = ([[.75, .25, 0, 0]], [[0, 0, 1, 1]], [[0]*4], [[1]*4], [[.5]*4])
        d, v = transition_delta(a, *args, fixed=a[0] == 99)
        np.testing.assert_array_equal(d, [[[3.5, 3.5, 3.5, 0]]])
        with self.assertRaises(ValueError):
            transition_delta(a, *args, fixed=a[0] >= 9)

    def test_line_support_and_zero_vector(self):
        a = np.array([[[2, 4], [0, 3], [5, 6]], [[0, 5], [0, 4], [1, 9]]])
        y, x = np.indices((3, 2))
        args = (a, (x == 0)*1., x)
        d, axes, ok = line_cast_residual(*args, direction="horizontal", ridge=4,
                                         fixed=(y == 2) & (x == 0))
        np.testing.assert_array_equal(ok, [True, True, False])
        np.testing.assert_array_equal(axes, [[2, 0], [0, 0], [0, 0]])
        np.testing.assert_array_equal(d[:, :, 1], [[2, 3, 0], [5, 4, 0]])
        np.testing.assert_array_equal(d[:, :, 0], 0)

    def test_line_transpose_and_fixed_donor(self):
        a = np.random.default_rng(27).normal(size=(4, 5, 7))
        y, x = np.indices((5, 7))
        m = (x+1)/7
        guard = x == 3
        expected = line_cast_residual(a, m, m, direction="horizontal", ridge=.2, fixed=guard)
        a[:, guard] = 1e10
        out, axes, ok = line_cast_residual(a.swapaxes(1, 2), m.T, m.T,
                                            direction="vertical", ridge=.2, fixed=guard.T)
        np.testing.assert_allclose(out.swapaxes(1, 2), expected[0])
        np.testing.assert_allclose(axes, expected[1])
        np.testing.assert_array_equal(ok, expected[2])

    def test_constant_gray_and_channel_difference(self):
        a = np.zeros((2, 2, 1))
        kw = dict(detail=2, smooth=.5, chroma=3)
        loss, grad = multiband_loss(a, a+2, a[0]+1, **kw)
        self.assertAlmostEqual(loss, 6)
        np.testing.assert_allclose(grad, 1.5)
        loss, grad = multiband_loss(a, [[[1], [1]], [[-1], [-1]]], a[0]+1, **kw)
        self.assertAlmostEqual(loss, 4.5)
        np.testing.assert_allclose(grad[:, 0, 0], [2.25, -2.25])

    def test_gradient_with_holes_and_edges(self):
        rng = np.random.default_rng(44)
        a, b = rng.normal(size=(2, 3, 5, 6))
        m = rng.uniform(.1, 4, size=(5, 6))
        m[1:4, 1:3] = 0

        def evaluate(v):
            return multiband_loss(a, v, m, detail=.9, chroma=.4, smooth=2)

        cost, g = evaluate(b)
        self.assertTrue((g[:, m == 0] == 0).all())
        b[:, m == 0] = -1e8
        self.assertAlmostEqual(evaluate(b)[0], cost)
        for idx in [(0, 0, 0), (1, 2, 3), (2, 4, 5), (1, 1, 1)]:
            step = np.zeros_like(b)
            step[idx] = 1e-5
            diff = (evaluate(b+step)[0]-evaluate(b-step)[0])/2e-5
            self.assertAlmostEqual(g[idx], diff, places=8)

    def test_weight_scaling_and_identity(self):
        a = np.arange(24.).reshape(2, 3, 4)
        m = np.linspace(.2, 1, 12).reshape(3, 4)
        kw = dict(detail=1, chroma=2, smooth=.6)
        cost, g = multiband_loss(a, a, m, **kw)
        self.assertEqual(cost, 0)
        self.assertFalse(g.any())
        for left, right in zip(multiband_loss(a, a*.9, m, **kw),
                               multiband_loss(a, a*.9, 3*m, **kw)):
            np.testing.assert_allclose(left, right, atol=1e-12)

    def test_invalid_parameters(self):
        a = np.ones((2, 3, 4))
        m = a[0]
        for weights, gain in [(m*0, 1), (-m, 1), (m, -1), (m[:-1], 1)]:
            with self.assertRaises(ValueError):
                multiband_loss(a, a, weights, detail=1, chroma=gain, smooth=1)
        with self.assertRaises(ValueError):
            line_cast_residual(a, m, m, direction="horizontal", ridge=0)
        with self.assertRaises(ValueError):
            transition_delta(a, m, m, m, 2*m, m)

