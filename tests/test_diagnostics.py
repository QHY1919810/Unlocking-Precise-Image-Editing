"""Offline checks for spatial support, coherent bias and outline geometry."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.diagnostics import color_bias_loss, ellipse_arc, opponent_features


@unittest.skipIf(np is None, "Install NumPy for diagnostic tests")
class DiagnosticTests(unittest.TestCase):
    def test_opponent_order_and_signed_contrast(self):
        rgb = np.array([[[1, 0]], [[0, .5]], [[0, 1]]])
        f = opponent_features(rgb, [[1, 1]], smoothing=0, radius=1)
        np.testing.assert_allclose(f[:, 0], [[.25, .5], [1, -.5], [0, .5],
                                             [-.125, .125], [.0625, .25]])

    def test_weighted_neighborhood_and_excluded_cells(self):
        rgb = np.tile([[[1., 0., .4]]], (3, 1, 1))
        m = [[1, .5, 0]]
        a = opponent_features(rgb, m, smoothing=1, radius=2)
        np.testing.assert_allclose(a[0, 0], [2/3, 2/3, 0])
        self.assertFalse(a[:, :, -1].any())
        rgb[:, :, -1] = 1.
        b = opponent_features(rgb, m, smoothing=1, radius=2)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(opponent_features(rgb, np.zeros_like(m), smoothing=0, radius=1).any())

    def test_same_energy_different_bias(self):
        m = [[1, 1]]
        cost, gradient, bias = color_bias_loss([.5], [[[.75, .75]]], m, strength=2)
        self.assertAlmostEqual(cost, 3/16)
        np.testing.assert_allclose(gradient, [[[.75, .75]]])
        np.testing.assert_allclose(bias, [.25])
        alternate, _, bias = color_bias_loss([.5], [[[.75, .25]]], m, strength=2)
        self.assertAlmostEqual(alternate, 1/16)
        self.assertEqual(bias[0], 0.)

    def test_field_derivative_and_protection(self):
        rng = np.random.default_rng(9)
        a = rng.normal(size=(3, 7, 6))
        b = rng.normal(size=a.shape)
        m = rng.choice([0., .4, 1.], size=a.shape[1:])
        direction = rng.normal(size=a.shape)

        def loss(x):
            return color_bias_loss(a, x, m, strength=.7)

        value, gradient, _ = loss(b)
        self.assertFalse(gradient[:, m == 0].any())
        self.assertEqual(loss(np.where(m, b, 1e180))[0], value)
        eps = 1e-5
        slope = (loss(b+eps*direction)[0]-loss(b-eps*direction)[0])/(2*eps)
        self.assertAlmostEqual(slope, np.sum(direction*gradient), places=8)

    def test_arc_quadrants_and_radial_scaling(self):
        points = np.array([[0., -3], [5., 0], [0., 3], [-5., 0]])
        d, length = ellipse_arc(points, [0, 0], [5, 3], segments=256)
        np.testing.assert_allclose(d, length*np.arange(4)/4)
        shifted = 2*points+[2, 1]
        result, _ = ellipse_arc(shifted, [2, 1], [5, 3], segments=256)
        np.testing.assert_allclose(result, d)

    def test_circle_seam(self):
        angles = np.array([[-.01, 0., .01], [.27, 1.4, 3.9]])
        xy = np.stack([np.sin(angles), -np.cos(angles)], axis=-1)
        d, length = ellipse_arc(xy, [0, 0], [2, 2], segments=32)
        self.assertAlmostEqual(length, 4*np.pi)
        np.testing.assert_allclose(d, 2*(angles % (2*np.pi)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ellipse_arc([[1, 1], [0, 0]], [0, 0], [2, 1], segments=64)
        with self.assertRaises(ValueError):
            ellipse_arc([1, 2], [0, 0], [1, 1], segments=10)
        with self.assertRaises(ValueError):
            color_bias_loss([1, 2], [[[1]]], [[1]], strength=1)
        with self.assertRaises(ValueError):
            color_bias_loss([0], [[[1]]], [[0]], strength=1)
        with self.assertRaises(ValueError):
            opponent_features(np.ones((3, 2, 2)), np.ones((2, 2)), smoothing=2, radius=1)

