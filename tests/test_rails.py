import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.rails import axial_average, knot_grid, path_weights
    from docs.library.operators.flight import sample_visible


@unittest.skipIf(np is None, "Requires NumPy")
class RailTests(unittest.TestCase):
    def test_round_join(self):
        p = [(1, 2), (4, 2), (4, 5)]
        m = path_weights((7, 7), p, radius=1, feather=1)
        self.assertAlmostEqual(m[1, 5], 2 - np.sqrt(2))
        self.assertEqual(m[3, 3], 1)
        self.assertEqual(m[4, 2], 0)
        np.testing.assert_allclose(m, path_weights((7, 7), p[::-1], radius=1, feather=1))

    def test_no_wrap_or_locked_seed(self):
        lock = np.zeros((5, 6), bool)
        lock[1, 0] = lock[2, 1] = True
        m = path_weights(lock.shape, [(0, 1), (0, 3)], radius=.2,
                         feather=.2, fixed=lock, expand=True)
        self.assertFalse(m[0].any())
        self.assertFalse(m[:, -1].any())
        self.assertFalse(m[lock].any())
        self.assertEqual(m[4, 1], 1)

    def test_diagonal_cross_section(self):
        y, x = np.indices((14, 14))
        a = np.stack([x + y, y - x])
        b, count = axial_average(a, [(2, 2), (10, 10)], [-2, 0, 2],
                                 radius=2, feather=.5, transverse_scale=.5)
        np.testing.assert_allclose(b[:, 7, 5], [12, 1])
        self.assertEqual(count[7, 5], 3)
        self.assertEqual(count[0, 12], 0)
        np.testing.assert_array_equal(b[:, count == 0], a[:, count == 0])

    def test_vertical_endpoint(self):
        a = np.arange(6).reshape(1, 6, 1)
        b, n = axial_average(a, [(0, 1), (0, 4)], [-9, 0, 1], radius=.1, feather=.2)
        np.testing.assert_allclose(b.ravel(), [0, 4/3, 2, 8/3, 3, 5])
        np.testing.assert_array_equal(n.ravel(), [0, 3, 3, 3, 3, 0])

    def test_excluded_taps(self):
        a = np.array([[[2, 900, 6, 4, 8]]])
        lock = np.array([[False, True, False, False, False]])
        hidden = np.array([[False, False, True, False, False]])
        b, n = axial_average(a, [(0, 0), (4, 0)], [-.5, .5], radius=1,
                             feather=1, fixed=lock, excluded=hidden)
        np.testing.assert_array_equal(n.ravel(), [2, 0, 1, 2, 2])
        np.testing.assert_allclose(b.ravel(), [2, 900, 4, 5, 7])
        b, n = axial_average(a, [(0, 0), (4, 0)], [1], radius=1,
                             feather=1, excluded=~hidden | hidden)
        self.assertFalse(n.any())
        np.testing.assert_array_equal(a, b)

    def test_identity_and_edge_units(self):
        p = [(0, 0), (4, 4)]
        xy, clipped = knot_grid((4, 4), p, p)
        self.assertFalse(clipped.any())
        a = np.arange(16).reshape(1, 4, 4)
        np.testing.assert_array_equal(sample_visible(a, xy)[0], a)
        q = [(0, 0), (2, 1), (4, 4)]
        g, m = knot_grid((4, 4), q, p)
        np.testing.assert_allclose(g[1, :, 0], [0, .25, 1.25, 2.75])
        np.testing.assert_array_equal(m[0], [True, False, False, False])
        g, m = knot_grid((4, 4), q, p, inverse=True)
        np.testing.assert_allclose(g[2, :, 0], [.5, 11/6, 2.5, 3])
        np.testing.assert_array_equal(m[1], [False, False, False, True])

    def test_reject_bad_geometry(self):
        p = [(0, 0), (4, 4)]
        for bad in ([(0, 0), (4, 3)], [(0, 0), (2, 0), (4, 4)],
                    [(0, 0), (3, 2), (1, 3), (4, 4)], [[np.nan, 3]]):
            with self.assertRaises(ValueError):
                knot_grid((4, 4), p, bad)
        for bad in ([(1, 1)]*2, [(1, 1)], p + [(0, np.inf)]):
            with self.assertRaises(ValueError):
                path_weights((4, 4), bad, radius=1, feather=1)
        for offsets in ([], [[1]], [True], [np.inf]):
            with self.assertRaises(ValueError):
                axial_average(np.ones((1, 4, 4)), p, offsets, radius=1, feather=1)
