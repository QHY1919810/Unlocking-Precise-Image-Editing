"""Check objective values, spatial conventions and observation derivatives."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.objectives import palette_loss, ramp_loss, shift_loss


@unittest.skipIf(np is None, "Install NumPy for loss checks")
class ObjectiveTests(unittest.TestCase):
    def test_fractional_disagreement(self):
        ref = [[[0, 1, 0]]]
        observed = [[[5, .5, .5]]]
        cost, grad, covered = shift_loss(ref, observed, [[1, 1, 1]], dx=.5)
        self.assertAlmostEqual(cost, .25)
        self.assertEqual(covered, 2/3)
        np.testing.assert_array_equal(grad, np.zeros((1, 1, 3)))

    def test_row_and_vertical_shifts(self):
        a = np.arange(12).reshape(1, 3, 4)
        b = np.array([[[0]*4, [99, 0, 1, 2], [5, 6, 7, 99]]])
        loss, g, fraction = shift_loss(a, b, np.ones((3, 4)), dx=[0, 1, -1], dy=1)
        self.assertEqual(fraction, .5)
        self.assertEqual(loss, 0)
        self.assertFalse(g.any())

    def test_channel_saturation_and_soft_boundary(self):
        target = [[[1, 1, 0]]]
        actual = [[[2, 0, 1]]]
        m = [[1, .5, 1]]
        loss, grad = palette_loss(target, actual, m, radius=1, strength=2, saturated=True)
        self.assertAlmostEqual(loss, (1.5+2*(np.sqrt(2)-1))/2.5)
        np.testing.assert_allclose(grad, [[[0, -1/2.5, (2+np.sqrt(2))/2.5]]])
        plain, _ = palette_loss(target, actual, m, radius=1, strength=0)
        self.assertEqual(plain, 1)

    def test_ramp_separation(self):
        u = np.array([[-1., 0., 1.]])
        a = 5+3*u+np.array([[1., -2., 1.]])
        loss, _, terms = ramp_loss(a, u, np.ones_like(u), intercept=3, slope=1)
        self.assertAlmostEqual(terms["level"], 4)
        self.assertAlmostEqual(terms["slope"], 8/3)
        self.assertAlmostEqual(terms["residual"], 2)
        self.assertAlmostEqual(sum(terms.values()), loss)

    def test_derivatives_and_zero_coverage(self):
        rng = np.random.default_rng(14)
        a = rng.uniform(size=(3, 4, 5))
        b = rng.normal(size=a.shape)
        m = rng.choice([0., .3, 1.], size=(4, 5))
        checks = [
            (b, lambda z: shift_loss(a, z, m, dx=[-.2, 0, 1, .75], dy=-1)),
            (b, lambda z: palette_loss(a, z, m, radius=.1, strength=.3)),
            (b[0], lambda z: ramp_loss(z, a[1], m, intercept=.4, slope=.7)),
        ]
        for x, evaluate in checks:
            loss, grad = evaluate(x)[:2]
            self.assertFalse(grad[..., m == 0].any())
            masked = np.where(m, x, 1e180)
            self.assertEqual(evaluate(masked)[0], loss)
            direction = rng.normal(size=x.shape)
            eps = 1e-5
            diff = (evaluate(x+eps*direction)[0]-evaluate(x-eps*direction)[0])/(2*eps)
            self.assertAlmostEqual(diff, np.sum(grad*direction), places=7)

    def test_failures(self):
        a = np.ones((1, 2, 3))
        m = a[0]
        for dx in (3, -5, [1], np.nan):
            with self.assertRaises(ValueError):
                shift_loss(a, a, m, dx=dx)
        with self.assertRaises(ValueError):
            shift_loss(a, a, m, dx=0, dy=.1)
        with self.assertRaises(ValueError):
            ramp_loss(m, m, m, intercept=0, slope=1)
        for mask, radius, strength in ((0*m, 1, 1), (2*m, 1, 1), (m, 0, 1), (m, 1, -1)):
            with self.assertRaises(ValueError):
                palette_loss(a, a, mask, radius=radius, strength=strength)

