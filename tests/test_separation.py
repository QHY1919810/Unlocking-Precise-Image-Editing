import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.separation import separation_loss


@unittest.skipIf(np is None, "Requires NumPy")
class SeparationTests(unittest.TestCase):
    def setUp(self):
        self.tone = np.array([[.25, .5, .75, -.5]])
        self.high = np.array([[[1, .5, 0, 0]], [[0, 0, 1, 0]]])
        self.low = np.array([[[0, 0, 1, 0]], [[0, 1, 0, 0]]])
        self.args = dict(margins=[.25, .5], weights=[2., 3.])

    def test_shared_and_weighted(self):
        cost, grad, gaps = separation_loss(self.tone, self.high, self.low, **self.args)
        np.testing.assert_allclose(gaps, [-5/12, .25])
        self.assertAlmostEqual(cost, 2*(2/3)**2+3/16)
        np.testing.assert_allclose(grad, [[-16/9, -8/9+1.5, 8/3-1.5, 0]])
        self.assertAlmostEqual(grad.sum(), 0.)

    def test_protect_before_normalization(self):
        fixed = np.array([[True, False, False, False]])
        original = self.high.copy()
        for value in [-1, 1]:
            self.tone[0, 0] = value
            loss, g, gaps = separation_loss(self.tone, self.high, self.low,
                                            protected=fixed, **self.args)
            self.assertAlmostEqual(loss, .5+3/16)
            np.testing.assert_allclose(gaps, [-.25, .25])
            np.testing.assert_allclose(g, [[0, -.5, .5, 0]])
        np.testing.assert_array_equal(self.high, original)

    def test_boundary_and_disabled(self):
        for threshold in [.25, .125]:
            loss, g, _ = separation_loss(self.tone, self.high, self.low,
                                         margins=[1, threshold], weights=[0, 2])
            self.assertEqual(loss, 0.)
            np.testing.assert_array_equal(g, np.zeros_like(self.tone))

    def test_directional_derivative(self):
        v = np.array([[.4, -.1, .2, .6]])
        def evaluate(t):
            return separation_loss(self.tone+t*v, self.high, self.low, **self.args)
        diff = (evaluate(1e-5)[0]-evaluate(-1e-5)[0])/2e-5
        self.assertAlmostEqual(diff, (evaluate(0)[1]*v).sum(), places=8)

    def test_invalid_support_and_scale(self):
        for args in [dict(protected=np.ones_like(self.tone, bool)),
                     dict(protected=np.zeros_like(self.tone)), dict(weights=[-1, 1]),
                     dict(margins=[0]), dict(margins=[3, 0]), dict(weights=[1, np.nan]),
                     dict(margins=[2, 2], weights=[1e308, 1])]:
            with self.assertRaises(ValueError):
                separation_loss(self.tone, self.high, self.low, **(self.args | args))
        for bad in (self.low, self.high[:1], -self.high, self.high*2, self.high*0):
            with self.assertRaises(ValueError):
                separation_loss(self.tone, bad, self.low, **self.args)
        with self.assertRaises(ValueError):
            separation_loss(self.tone*2, self.high, self.low, **self.args)
