"""Numerical tests for local corrections on bounded feature grids."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.local_edges import (
        offset_shadow, paired_detail, strip_smoothing,
    )


@unittest.skipIf(np is None, "Install NumPy for local feature checks")
class LocalEdgesTests(unittest.TestCase):
    def test_signed_pair_cap_and_missing_sides(self):
        a = np.array([[[3., 0., 4., 2., 0.]]])
        w = np.array([[1., .5, 1., 1., 1.]])
        delta = paired_detail(a, w, direction="rows", distance=1, gain=2, limit=3)
        np.testing.assert_array_equal(delta, [[[0, -1.5, 3, 0, 0]]])
        self.assertFalse(paired_detail(a, w, direction="columns", distance=1,
                                       gain=2, limit=3).any())

    def test_pair_cannot_jump_a_mask_gap(self):
        a = np.array([[[0., 3., 1., 0., 0.]]])
        m = np.ones((1, 5))
        opts = dict(direction="rows", distance=2, gain=1, limit=2)
        self.assertEqual(paired_detail(a, m, **opts)[0, 0, 2], 1)
        m[0, 1] = 0
        self.assertFalse(paired_detail(a, m, **opts).any())

    def test_strip_mean_and_segment_isolation(self):
        a = np.array([[[1., 4., 20., -2., 6.]]])
        mask = np.array([[1., .5, 0., 1., 1.]])
        old = a.copy()
        delta = strip_smoothing(a, mask, direction="rows", radius=20)
        np.testing.assert_allclose(a+delta, [[[2., 3., 20., 2., 2.]]])
        np.testing.assert_array_equal(old, a)
        a[:, :, 2:] = 1e7
        again = strip_smoothing(a, mask, direction="rows", radius=20)
        np.testing.assert_array_equal(again[:, :, :2], delta[:, :, :2])

    def test_columns_match_transposed_rows(self):
        rng = np.random.default_rng(29)
        a, m = rng.normal(size=(3, 11, 4)), rng.random((11, 4))
        m[5, :] = 0
        for fn, kw in [(paired_detail, dict(distance=2, gain=-.6, limit=.2)),
                       (strip_smoothing, dict(radius=3))]:
            actual = fn(a, m, direction="columns", **kw)
            expected = fn(a.swapaxes(1, 2), m.T, direction="rows", **kw)
            np.testing.assert_allclose(actual, expected.swapaxes(1, 2))
            self.assertFalse(actual[:, 5].any())

    def test_shadow_sign_and_no_wrap(self):
        a = np.zeros((5, 7))
        a[1, 1] = 1
        a[0, 6] = 1
        target = np.ones_like(a)
        target[2, 3] = .4
        moved = offset_shadow(a, target, offset=(2, 1), radius=0)
        self.assertAlmostEqual(moved.sum(), .4)
        self.assertEqual(moved[2, 3], .4)
        self.assertFalse(offset_shadow(a, target, offset=(-7, 0), radius=2).any())

    def test_shadow_zero_padding_and_protection(self):
        a = np.zeros((3, 4))
        a[1, 1] = 1
        m = np.ones_like(a)
        m[0, 1] = 0
        result = offset_shadow(a, m, offset=(-1, -1), radius=1)
        expected = np.zeros_like(a)
        expected[:2, 0] = 1/9
        np.testing.assert_allclose(result, expected)
        large = offset_shadow(a, m, offset=(0, 0), radius=5)
        np.testing.assert_allclose(large, m*(1-a)/121)

    def test_invalid_arguments(self):
        a = np.ones((2, 5, 4))
        m = a[0]
        for bad in (m*2, m*np.nan, m[:, :2]):
            with self.assertRaises(ValueError):
                strip_smoothing(a, bad, direction="rows", radius=1)
        for radius in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                strip_smoothing(a, m, direction="rows", radius=radius)
        with self.assertRaises(ValueError):
            paired_detail(a, m, direction="diagonal", distance=1, gain=1, limit=1)
        with self.assertRaises(ValueError):
            paired_detail(a, m, direction="rows", distance=1, gain=1, limit=0)
        for offset in [(1.5, 0), (1,), None]:
            with self.assertRaises(ValueError):
                offset_shadow(m, m, offset=offset, radius=1)


if __name__ == "__main__":
    unittest.main()
