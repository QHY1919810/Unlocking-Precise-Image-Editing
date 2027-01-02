import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.strips import band_stats, side_prior


@unittest.skipIf(np is None, "Requires NumPy")
class StripTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((5, 11))
        self.a = np.stack((3*x - y, x + 2*y))
        self.left, self.right = x < 3, x > 7
        self.target = (x >= 3) & (x <= 7)
        self.y, self.x = y, x

    def test_sloped_field_and_irregular_donors(self):
        left = self.left & (self.x != self.y % 3)
        src = self.a.copy()
        src[:, self.target] = -500
        for smooth in (False, True):
            out, mask = side_prior(src, left, self.right, self.target, minimum=2, smooth=smooth)
            np.testing.assert_array_equal(mask, self.target)
            np.testing.assert_allclose(out, self.a, atol=1e-12)
        self.assertTrue((src[:, self.target] == -500).all())

    def test_exclusions_and_no_vertical_leak(self):
        fixed = (self.x == 5) | ((self.y == 2) & self.left)
        a = self.a.copy()
        a[:, fixed | (self.y == 2)] = 999
        out, ok = side_prior(a, self.left | self.target, self.right, self.target,
                             minimum=2, smooth=True, fixed=fixed)
        np.testing.assert_array_equal(ok, self.target & ~fixed & (self.y != 2))
        np.testing.assert_array_equal(out[:, ~ok], a[:, ~ok])
        np.testing.assert_allclose(out[:, ok], self.a[:, ok])

    def test_smoothing_and_fallback(self):
        a = (self.y == 2).astype(float)[None]
        out, _ = side_prior(a, self.left, self.right, self.target, minimum=3, smooth=True)
        np.testing.assert_allclose(out[0, :, 5], [0, .25, .5, .25, 0])
        for l, r in [(self.right, self.left), (self.left, self.left),
                     (self.left, self.x > 9)]:
            out, ok = side_prior(a, l, r, self.target, minimum=2)
            self.assertFalse(ok.any())
            np.testing.assert_array_equal(out, a)

    def test_no_extrapolation(self):
        a = self.a[:, :1]
        x = self.x[:1]
        out, ok = side_prior(a, x == 2, x == 7, (x == 1) | (x == 4) | (x == 8),
                             minimum=1, smooth=True)
        np.testing.assert_array_equal(ok, x == 4)
        np.testing.assert_allclose(out, a)

    def test_signed_bands(self):
        tone = [[2, 6, 100, 9]]
        depth = [[-1, 0, .5, 1]]
        counts, mean, std = band_stats(tone, depth, [(-1, 1), (0, 2), (2, 3)],
                                       excluded=[[False, False, True, False]])
        np.testing.assert_array_equal(counts, [2, 2, 0])
        np.testing.assert_allclose(mean, [4, 7.5, np.nan])
        np.testing.assert_allclose(std, [2, 1.5, np.nan])

    def test_invalid(self):
        for count in (0, True, 1.5):
            with self.assertRaises(ValueError):
                side_prior(self.a, self.left, self.right, self.target, minimum=count)
        for bands in ([[0, 0]], [[0, np.inf]], [0, 1]):
            with self.assertRaises(ValueError):
                band_stats(self.x, self.y, bands)
        with self.assertRaises(ValueError):
            band_stats(self.x, self.y[:, 1:], [[0, 2]])
