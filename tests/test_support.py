"""Offline checks for spatial support and local diagnostics."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.support import region_peaks, rounded_regions, smooth_modes


@unittest.skipIf(np is None, "requires NumPy")
class SupportTests(unittest.TestCase):
    def test_corners_and_margin(self):
        lab = rounded_regions((17, 17), (2, 2, 14, 14), (6, 0, 4, 0), margin=.25)
        self.assertEqual([lab[y, x] for y, x in [(3, 3), (3, 13), (13, 13), (13, 3)]],
                         [0, 1, -1, 1])
        self.assertEqual(lab[2, 8], -1)
        self.assertEqual(lab[8, 8], 1)
        self.assertEqual(lab[1, 8], 0)

    def test_occlusion_and_protection(self):
        lock = np.zeros((11, 15), bool)
        lock[6, 1::3] = True
        lab = rounded_regions(lock.shape, (2, 1, 9, 9), [0]*4, margin=.5,
                              shadow=(4, 0), protected=lock)
        np.testing.assert_array_equal(lab[5], [0, 0, -1, 1, 1, 1, 1, 1, 1, -1, 2, 2, 2, -1, 0])
        self.assertTrue((lab[lock] == -1).all())

    def test_bad_geometry(self):
        for radius, gap, offset in [(3, 0, None), (-1, 1, None), (0, -1, None), (1, 1, (2,))]:
            with self.assertRaises(ValueError):
                rounded_regions((5, 8), (1, 0, 7, 4), [radius]*4, margin=gap, shadow=offset)

    def test_smooth_and_alternating(self):
        y, x = np.indices((10, 16))
        a = np.stack([x-7.5, 1-2*(y % 2)])
        rows, scores, center = smooth_modes(a, np.ones_like(x), count=2, radius=1, ridge=.01)
        np.testing.assert_allclose(center, 0, atol=1e-12)
        self.assertGreater(scores[0], .9)
        self.assertLess(scores[1], .1)
        self.assertGreater(rows[0, 0], 0)
        self.assertAlmostEqual(rows[0, 1], 0)

    def test_weighted_modes_and_holes(self):
        a = np.random.default_rng(80).normal(size=(3, 6, 8))
        m = np.linspace(0, 1, 48).reshape(6, 8)
        m[2:4, 2:6] = 0
        rows, scores, center = smooth_modes(a, m, count=3, radius=1, ridge=.03)
        np.testing.assert_allclose(center, (a*m).sum((1, 2))/m.sum())
        b = a-center[:, None, None]
        cov = (b*m).reshape(3, -1)@b.reshape(3, -1).T/m.sum()+.03*np.eye(3)
        np.testing.assert_allclose(rows@cov@rows.T, np.eye(3), atol=1e-12)
        a[:, m == 0] = 1e10
        again = smooth_modes(a, m, count=3, radius=1, ridge=.03)
        for old, new in zip((rows, scores, center), again):
            np.testing.assert_array_equal(old, new)

    def test_rank_and_parameter_failures(self):
        y, x = np.indices((5, 5))
        a = np.stack([x, x])
        m = np.ones_like(x)
        for count, radius, ridge, region in [(2, 1, 1, m), (1, 5, 1, m), (1, 1, 0, m),
                                              (1, 0, 1, m), (1, 1, 1, m*0), (1, 1, 1, m*2)]:
            with self.assertRaises(ValueError):
                smooth_modes(a, region, count=count, radius=radius, ridge=ridge)
        with self.assertRaises(ValueError):
            smooth_modes(a*0+.1, m, count=1, radius=1, ridge=1)

    def test_peaks_and_ties(self):
        a = np.zeros((2, 5, 7), np.uint8)
        b = a.copy()
        b[0, 1, 5] = b[1, 3, 1] = 70
        y, x = np.indices(a.shape[1:])
        means, peaks, xy, counts = region_peaks(a, b, [y >= 0, x < 2, y == 4])
        np.testing.assert_array_equal(counts, [35, 10, 7])
        np.testing.assert_array_equal(means, [2, 3.5, 0])
        np.testing.assert_array_equal(peaks, [35, 35, 0])
        np.testing.assert_array_equal(xy, [[5, 1], [1, 3], [0, 4]])

    def test_invalid_comparisons(self):
        a = np.ones((2, 5, 7))
        for masks in [a, a < 0, a[:0] > 0, a[:, :, :-1] > 0]:
            with self.assertRaises(ValueError):
                region_peaks(a, a, masks)
        with self.assertRaises(ValueError):
            region_peaks(a, a[:1], a > 0)

