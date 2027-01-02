"""Offline numerical and preservation checks."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.calibration import edge_loss, grouped_tone_loss, material_gate


@unittest.skipIf(np is None, "Install NumPy for calibration tests")
class CalibrationTests(unittest.TestCase):
    def test_joint_match(self):
        a = np.array([[[0, 0, 1, 1, 0]], [[1, 1, 0, 0, 1]]])
        b = a[:, :, [0, 2, 1, 3, 4]]
        m = [[.25, 1, 1, 1, 0]]
        args = dict(center=[0, 1], scale=1)
        gate = material_gate(a, b, m, **args)
        expected = [[.25, np.exp(-.5), np.exp(-.5), np.exp(-1.), 0]]
        np.testing.assert_allclose(gate, expected)
        np.testing.assert_allclose(material_gate(b, a, m, **args), gate)

    def test_reject_bad_material(self):
        a = np.ones((2, 1, 3))
        for c, s in (([0], 1), ([0, 1], 0), ([0, np.nan], 1)):
            with self.assertRaises(ValueError):
                material_gate(a, a, a[0], center=c, scale=s)

    def test_channel_assignment_and_offset_blindness(self):
        a = np.arange(15).reshape(1, 3, 5)**2
        a = np.concatenate((a, -a))
        b = a[::-1]+8
        m = np.ones((3, 5))
        cost, grad = edge_loss(a, b, m, order=[1, 0])
        self.assertEqual(cost, 0.)
        np.testing.assert_array_equal(grad, 0.)
        self.assertGreater(edge_loss(a, b, m, order=[0, 1])[0], 0.)

    def test_endpoint_support(self):
        a = np.zeros((1, 1, 5))
        b = np.array([[[1, 3, 50, 4, 5]]])
        m = np.array([[1, .5, 0, 1, 1]])
        for axes in ((0, 1, 2), (0, 2, 1)):
            cost, grad = edge_loss(a.transpose(axes), b.transpose(axes),
                                   m.transpose(axes[1]-1, axes[2]-1), order=[0])
            self.assertAlmostEqual(cost, 2.)
            np.testing.assert_allclose(grad.transpose(axes), np.array([[[-4, 4, 0, -4, 4]]])/3)

    def test_edge_rejections(self):
        a = np.ones((2, 1, 3))
        for m, order in ((a[0], [1, 1]), (a[0], [0., 1.]), (a[0], [2, 0]),
                         ([[1, 0, 1]], [0, 1]), (2*a[0], [0, 1])):
            with self.assertRaises(ValueError):
                edge_loss(a, a, m, order=order)

    def test_group_balance_and_subgradient(self):
        b = np.array([[[1, 3, 6, -4, 0]]])
        ids = [[0, 0, 1, -1, 2]]
        cost, grad = grouped_tone_loss(b, ids, [[2], [4], [0]], [2, 1, 1],
                                       absolute=.5, bias=2)
        self.assertEqual(cost, 16.)
        np.testing.assert_allclose(grad, [[[-2.5, 2.5, 12.5, 0, 0]]])
        labels = np.zeros((1, 5), dtype=np.uint8)
        value, _ = grouped_tone_loss(b, labels, [[0]], [1], absolute=0, bias=0)
        self.assertAlmostEqual(value, 12.4)

    def test_bad_groups(self):
        z = np.zeros((1, 1, 3))
        for ids, w, alpha in (([0, 0, -1], [1, 2], 1), ([-2, 0, 1], [1, 1], 0),
                              ([0, 1, 2], [1, 2], 1), ([0., 1., 0.], [1, 2], 1),
                              ([0, 1, 0], [0, 1], 1), ([0, 1, 0], [1, 1], -1)):
            with self.assertRaises(ValueError):
                grouped_tone_loss(z, [ids], [[1], [2]], w, absolute=alpha, bias=0)

    def test_gradients(self):
        rng = np.random.default_rng(10)
        a, b, v = rng.normal(size=(3, 3, 4, 5))
        m = rng.uniform(size=b.shape[1:])
        ids = rng.integers(-1, 3, m.shape)
        m[ids < 0] = 0.
        colors = rng.normal(size=(3, 3))
        edge = lambda x: edge_loss(a, x, m, order=[2, 0, 1])
        tone = lambda x: grouped_tone_loss(x, ids, colors, [1, .5, 3], absolute=.4, bias=.7)
        for function in (edge, tone):
            cost, grad = function(b)
            untouched = b.copy()
            untouched[:, ids < 0] += 10
            self.assertEqual(cost, function(untouched)[0])
            np.testing.assert_array_equal(grad[:, ids < 0], 0)
            step = 1e-5
            plus, minus = (function(b+s*v)[0] for s in (step, -step))
            self.assertAlmostEqual((plus-minus)/(2*step), np.sum(v*grad), places=8)

