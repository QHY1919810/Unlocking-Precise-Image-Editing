"""Offline checks for cosine correspondence and layered sampling."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.correspondence import cosine_loss, reproject_layers, strip_spectrum


@unittest.skipIf(np is None, "Install NumPy for correspondence checks")
class CorrespondenceTests(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(81).normal(size=(3, 5, 8))
        self.b = np.random.default_rng(72).normal(size=self.a.shape)

    def test_full_modes_both_flips(self):
        cost, grad = cosine_loss(self.a, self.b, modes=(5, 8), flip=(True, True))
        error = self.b-self.a[:, ::-1, ::-1]
        self.assertAlmostEqual(cost, np.mean(error**2))
        np.testing.assert_allclose(grad, 2*error/error.size, atol=1e-14)

    def test_different_sizes_and_orientation(self):
        def wave(h, w):
            y, x = np.indices((h, w))
            return (3+np.cos((x+.5)*np.pi/w)*np.cos((y+.5)*np.pi/h))[None]
        a = wave(7, 4)
        b = wave(5, 9)[:, ::-1]
        cost, grad = cosine_loss(a, b, modes=(4, 3), flip=(True, False))
        self.assertLess(cost, 1e-25)
        np.testing.assert_allclose(grad, 0, atol=1e-14)
        self.assertGreater(cosine_loss(a, b, modes=(4, 3))[0], .9)

    def test_truncated_gradient_and_blind_spot(self):
        def measure(x):
            return cosine_loss(self.a[:, :4], x, modes=(3, 2), flip=(False, True))
        _, grad = measure(self.b)
        direction = np.random.default_rng(9).normal(size=self.b.shape)
        eps = 1e-5
        slope = (measure(self.b+eps*direction)[0]-measure(self.b-eps*direction)[0])/(2*eps)
        self.assertAlmostEqual(slope, np.sum(grad*direction), places=8)
        self.assertLess(cosine_loss(self.a, self.a[:, :, ::-1], modes=(1, 1))[0], 1e-25)

    def test_fractional_strip(self):
        x = np.arange(8)
        signal = 2+np.cos((x+.5)*np.pi/8)
        data = np.tile(signal, (2, 3, 1))
        centers = np.array([2.5, 4, 5.25])
        steps = np.array([.5, 1.25, .8])
        out = strip_spectrum(data, centers, samples=3, modes=1, spacing=steps)
        coords = centers[:, None]+steps[:, None]*np.arange(-1, 2)
        expected = (2+np.cos((coords+.5)*np.pi/8)).mean(axis=1)
        np.testing.assert_allclose(out[:, :, 0], np.tile(expected, (2, 1)))

    def test_integer_strip_energy(self):
        out = strip_spectrum(self.a, np.full(5, 3.5), samples=4, modes=4)
        patch = self.a[:, :, 2:6]
        np.testing.assert_allclose(out[:, :, 0], patch.mean(axis=2))
        np.testing.assert_allclose((out**2).sum(axis=2), (patch**2).mean(axis=2))

    def test_same_source_and_layer_order(self):
        a = [[[1, 2, 4]]]
        back = ([[[2, 0], [0, 0], [0, 0]]], [[1, 0, 0]])
        front = ([[[1, 0], [0, 0], [1, 0]]], [[.5, .25, 1]])
        out, weight = reproject_layers(a, [back, front], fixed=[[False, False, True]])
        np.testing.assert_allclose(out, [[[3, 1.75, 4]]])
        np.testing.assert_allclose(weight, [[1, .25, 0]])
        reverse, _ = reproject_layers(a, [front, back])
        self.assertEqual(reverse[0, 0, 0], 4)

    def test_mirrored_edges_and_occlusion(self):
        a = [[[2, 4, 8]]]
        layer = ([[[-1.5, -5], [3, 0], [8, 0]]], [[1, 1, 1]])
        same, weight = reproject_layers(a, [layer])
        np.testing.assert_array_equal(same, a)
        self.assertFalse(weight.any())
        out, _ = reproject_layers(a, [layer], outside="reflect")
        np.testing.assert_allclose(out, [[[3, 8, 8]]])
        out, weight = reproject_layers(a, [layer], outside="reflect",
                                       occluded=[[True, False, True]])
        np.testing.assert_allclose(out, [[[4, 4, 8]]])
        np.testing.assert_array_equal(weight, [[1, 0, 0]])

    def test_bad_inputs(self):
        for modes in [(0, 1), (6, 3), (True, 2), (1, 2.5)]:
            with self.assertRaises(ValueError):
                cosine_loss(self.a, self.b, modes=modes)
        for centers, step in [([0]*5, 1), ([2]*4, 1), ([3]*5, 0), ([4]*5, np.nan)]:
            with self.assertRaises(ValueError):
                strip_spectrum(self.a, centers, samples=4, modes=2, spacing=step)
        with self.assertRaises(ValueError):
            reproject_layers(self.a, [(np.zeros((5, 8, 2)), np.full((5, 8), 1.1))])

