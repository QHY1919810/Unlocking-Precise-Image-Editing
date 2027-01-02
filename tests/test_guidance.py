import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.guidance import drift_trust, shared_detail


@unittest.skipIf(np is None, "Requires NumPy")
class GuidanceTests(unittest.TestCase):
    def test_disagreement_and_padding(self):
        a = np.zeros((2, 2, 3))
        b = a.copy()
        b[0, 0, 0] = 2
        trust = drift_trust(a, b, np.ones((2, 3)), scale=3)
        np.testing.assert_allclose(trust, [[.4, .5, 1], [.4, .5, 1]])

    def test_cross_channel_fit_and_cap(self):
        guide = np.array([[[1.]], [[2.]]])
        detail = np.array([[[5.]], [[1.]]])
        out, beta = shared_detail(detail, guide, [[.5]], ridge=2, limit=3)
        np.testing.assert_allclose(beta, 1)
        np.testing.assert_allclose(out, .5*guide)
        out, beta = shared_detail(detail, guide, [[1]], ridge=2, limit=.3)
        np.testing.assert_allclose(beta, .3)
        np.testing.assert_allclose(out, .3*guide)

    def test_disjoint_and_opposed(self):
        a = np.ones((1, 1, 5))
        for b in (-a, a*0):
            out, beta = shared_detail(a, b, [[1]*5], ridge=1, limit=1)
            self.assertFalse(out.any() or beta.any())
        self.assertFalse(drift_trust(a, a, [[0]*5], scale=1).any())
        out, beta = shared_detail(a, a, [[0]*5], ridge=1, limit=1)
        self.assertFalse(out.any() or beta.any())

    def test_exclusion_and_soft_support(self):
        a = np.array([[[1., 4., 1e5]]])
        b = np.array([[[1., 2., 1e5]]])
        region = [[1, .5, 0]]
        np.testing.assert_allclose(drift_trust(a, b, region, scale=3), [[.2, .2, 0]])
        out, beta = shared_detail(a, b, region, ridge=1, limit=3)
        np.testing.assert_allclose(beta, [[10/9, 10/9, 0]])
        np.testing.assert_allclose(out, beta[None])
        for field in (a, b):
            field[0, 0, -1] = -7
            np.testing.assert_array_equal(shared_detail(a, b, region, ridge=1, limit=3)[0], out)

    def test_invalid(self):
        a = np.ones((2, 2, 3))
        m = np.ones((2, 3))
        for bad in (0, -1, np.inf, True):
            with self.assertRaises(ValueError):
                drift_trust(a, a, m, scale=bad)
            with self.assertRaises(ValueError):
                shared_detail(a, a, m, ridge=bad, limit=1)
        with self.assertRaises(ValueError):
            shared_detail(a, a[:1], m, ridge=1, limit=1)
        with self.assertRaises(ValueError):
            drift_trust(a, a, m*2, scale=1)
