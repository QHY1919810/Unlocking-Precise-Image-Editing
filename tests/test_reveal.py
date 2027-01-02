import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.reveal import (
        static_clearance, directional_feather, reveal_plane, texture_moments,
    )


@unittest.skipIf(np is None, "Requires NumPy")
class RevealTests(unittest.TestCase):
    def test_hollow_ring_and_short_segment(self):
        p = [[0, 0], [3, 4], [6, 0], [0, 9], [0, 12], [2, 11]]
        d = static_clearance(p, rings=[(0, 0, 5, 1)], segments=[(0, 8, 0, 10, 1)])
        np.testing.assert_allclose(d, [4, -1, 0, -1, 1, np.sqrt(5)-1])

    def test_direction_and_lock(self):
        d = np.ones((1, 5))
        advance = np.array([[-2, -1, 0, 1, 2]])
        m = directional_feather(d, advance, trailing=(1, 2), leading=(0, 1),
                                transition=(-1, 1), fixed=advance == -2)
        np.testing.assert_allclose(m, [[0, 1, .5, 0, 0]])

    def test_constant_and_missing_support(self):
        a = np.full((2, 3, 6), 7.)
        known = np.zeros((3, 6), bool)
        known[:, 0] = True
        a[:, ~known] = -1
        b, ok = reveal_plane(a, known, ~known, radius=2, bandwidth=3, ridge=.1, limit=1)
        self.assertEqual(ok.sum(), 6)
        np.testing.assert_allclose(b[:, ok], 7)
        np.testing.assert_array_equal(b[:, ~ok], a[:, ~ok])
        np.testing.assert_array_equal(a[:, ~known], -1)

    def test_slope_cap_and_no_feedback(self):
        a = np.array([[[0., 2., 90., 80., 70.]]])
        known = np.array([[True, True, False, False, False]])
        opts = dict(radius=2, bandwidth=2, ridge=.00001, limit=.1)
        b, ok = reveal_plane(a, known, ~known, **opts)
        mean = 2/(1+np.exp(-3/8))
        self.assertAlmostEqual(b[0, 0, 2], mean+.1)
        self.assertAlmostEqual(b[0, 0, 3], 2)
        self.assertFalse(ok[0, 4])
        a[:, ~known] = 1e7
        np.testing.assert_array_equal(b[:, ok], reveal_plane(a, known, ~known, **opts)[0][:, ok])

    def test_no_periodic_pairing(self):
        a = np.array([[0, 1, 1, 4]])
        m, q, n = texture_moments(a, [[1, 0], [-1, 0], [4, 0]], radius=0, scale=1)
        np.testing.assert_allclose(m[:, 0], [[.5, 0, .75, 0], [0, .5, 0, .75], [0, 0, 0, 0]])
        np.testing.assert_allclose(q, m*m)
        np.testing.assert_array_equal(n[:, 0], [[1, 1, 1, 0], [0, 1, 1, 1], [0, 0, 0, 0]])

    def test_both_endpoints_must_be_valid(self):
        a = np.array([[0, 1, 90, 4, 4]])
        m, q, n = texture_moments(a, [[1, 0]], radius=10, scale=1, excluded=a > 10)
        np.testing.assert_array_equal(n.ravel(), [2, 2, 0, 2, 2])
        np.testing.assert_allclose(m.ravel(), [.25, .25, 0, .25, .25])
        np.testing.assert_allclose(q.ravel(), [.125, .125, 0, .125, .125])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            static_clearance([[0, 1]])
        with self.assertRaises(ValueError):
            static_clearance([[0, 1]], segments=[(1, 2, 1, 2, .5)])
        m = np.eye(3, dtype=bool)
        with self.assertRaises(ValueError):
            reveal_plane(np.ones((1, 3, 3)), m, m, radius=2, bandwidth=1, ridge=.3, limit=1)
        with self.assertRaises(ValueError):
            directional_feather(m*1, m*1, trailing=(1, 1), leading=(2, 3), transition=(1, 2))
        for step in ([], [(0, 0)], [(1., .5)]):
            with self.assertRaises(ValueError):
                texture_moments(m*1, step, radius=1, scale=.2)
