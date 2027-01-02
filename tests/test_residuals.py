"""Regression tests for scene-relative residual controls."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.residuals import balanced_contour, novel_detail, sampled_drift


@unittest.skipIf(np is None, "Install NumPy for feature checks")
class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(5).normal(size=(4, 8, 13))
        self.m = np.zeros((8, 13))
        self.m[:6, 2:10] = 1
        self.m[1, 3:8] = .3
        self.args = dict(limit=.2, min_norm=1e-6, radius=1)

    def test_contour_compensation(self):
        change = np.array([[[4, 1, 1]]])
        region = np.array([[1, 1, 0]])
        d = balanced_contour(change, region, [[1, 0, 1]], limit=1)
        np.testing.assert_allclose(d, [[[-.5, .5, 0]]])
        self.assertFalse(balanced_contour(change, region*0, region, limit=1).any())

    def test_soft_region_preserves_sums_after_limiting(self):
        m = self.m
        d = balanced_contour(self.x, m, np.ones_like(m), limit=.12)
        self.assertTrue(d.any())
        np.testing.assert_allclose(d.sum(axis=(1, 2)), 0, atol=1e-13)
        self.assertTrue((abs(d) <= .12*m+1e-15).all())
        np.testing.assert_allclose(balanced_contour(self.x+3, m, np.ones_like(m), limit=.12),
                                   d, atol=1e-14)

    def test_sample_direction_and_cap(self):
        change = np.array([[[3, 6, -3, 4]], [[4, 8, -4, -3]]])
        m = [[0, .5, 1, 1]]
        sample = [[1, 0, 0, 0]]
        d = sampled_drift(change, m, sample, max_fraction=1.5, min_norm=.01)
        np.testing.assert_allclose(d, [[[0, -2.25, 0, 0]], [[0, -3, 0, 0]]], atol=1e-15)
        self.assertFalse(sampled_drift(change, m, sample, max_fraction=1, min_norm=5).any())

    def test_cancelling_sample(self):
        x = np.array([[[1., -1., 1.]]])
        d = sampled_drift(x, [[0, 0, 1]], [[1, 1, 0]], max_fraction=1, min_norm=.1)
        self.assertFalse(d.any())

    def test_novel_direction_survives_cap(self):
        ref = np.array([[[1, -1]], [[2, -2]]])
        extra = np.array([[[2, -2]], [[-1, 1]]])
        d = novel_detail(ref, 2*ref+extra, [[1, .5]], **self.args)
        np.testing.assert_allclose(d, extra*np.array([[.2, .1]])/np.sqrt(5))
        np.testing.assert_allclose((d*ref).sum(axis=0), 0, atol=1e-14)

    def test_weak_guide_and_parallel_change(self):
        m = self.m
        self.assertFalse(novel_detail(self.x*0, self.x, m, **self.args).any())
        d = novel_detail(self.x, 2*self.x+1, m, **self.args)
        np.testing.assert_allclose(d, 0, atol=1e-13)

    def test_outside_values_and_soft_limits(self):
        x = self.x
        m = self.m
        y = np.roll(x, 1, axis=1)
        d = novel_detail(x, y, m, **self.args)
        changed = novel_detail(np.where(m, x, 5), np.where(m, y, -3), m, **self.args)
        np.testing.assert_array_equal(d, changed)
        self.assertTrue((np.linalg.norm(d, axis=0) <= m*.2+1e-15).all())

    def test_validation(self):
        m = self.m
        x = self.x
        for sample in (m*0, m*2, m.T, -m, m*np.nan):
            with self.assertRaises(ValueError):
                sampled_drift(x, m, sample, min_norm=1, max_fraction=1)
        for key, value in (("min_norm", 0), ("radius", .5), ("limit", np.inf)):
            with self.assertRaises(ValueError):
                novel_detail(x, x, m, **{**self.args, key: value})
        with self.assertRaises(ValueError):
            balanced_contour(x, m, m, limit=-.1)
        with self.assertRaises(ValueError):
            novel_detail(x, x[:1], m, **self.args)

