import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.tracking import contact_masks, seed_moments, steer_features


@unittest.skipIf(np is None, "Requires NumPy")
class TrackingTests(unittest.TestCase):
    def test_reveal_and_front_priority(self):
        a = np.array([[1, 1, 1, 0, 0, 1]], bool)
        b = np.array([[0, 1, 0, 0, 0, 0]], bool)
        flow = np.zeros((1, 6, 2))
        flow[..., 0] = 1
        new = np.array([[0, 1, 1, 1, 0, 0]], bool)
        front = np.array([[0, 0, 1, 1, 0, 1]], bool)
        masks = contact_masks(a, b, new, front, flow)
        for mask, indices in zip(masks, [[0], [3], [2], [5]]):
            np.testing.assert_array_equal(np.flatnonzero(mask), indices)

    def test_no_clamping_or_wrap(self):
        a = np.ones((2, 1), bool)
        b = ~a
        flow = np.array([[[0, -1]], [[0, -.5]]])
        _, _, hit, off = contact_masks(a, b, b, a, flow)
        np.testing.assert_array_equal(hit[:, 0], [False, True])
        np.testing.assert_array_equal(off[:, 0], [True, False])

    def seed(self, a, b, k, g, trusted, shift=(0, 0)):
        return seed_moments(a, b, k, g, trusted, shift=shift, age=(2, 9),
                            cosine_min=.1, ratio=(.25, 8), gain=.5, decay=.5)

    def test_transport_and_bounds(self):
        g = np.ones((2, 3, 4))
        trusted = np.ones((3, 4), bool)
        trusted[0, 2] = False
        m, v, used = self.seed(g*3, g*5, trusted.astype(int)*2 + 2,
                               g, trusted, shift=(1, -1))
        self.assertEqual(used.sum(), 5)
        self.assertFalse(used[-1].any() or used[:, 0].any() or used[0, 2])
        np.testing.assert_array_equal(m[:, used], np.full((2, 5), .46875))
        np.testing.assert_array_equal(v, 2*m)
        self.assertFalse(m[:, ~used].any())
        self.assertTrue(trusted[1, 0])

    def test_disagreement_and_expired_state(self):
        k = np.array([[2, 2, 1, 10, 4, 4, 4, 9]])
        g = np.ones((1, 1, 8))
        a = g.copy()
        a[0, 0, 0] = -1
        g[0, 0, 1] = 0
        b = np.array([[[1, 1, 1, 1, .25, 8, 1, 1]]])
        args = a, b, k, g, k > 0
        _, _, used = self.seed(*args)
        np.testing.assert_array_equal(np.flatnonzero(used), [6, 7])
        self.assertFalse(self.seed(*args, shift=(0, 1))[2].any())

    def test_norm_and_diagonal(self):
        a = np.zeros((2, 3, 3))
        a[:, 1, 1] = [0, 5]
        a[:, 0, 0] = a[:, 2, 2] = [3, 0]
        b, used = steer_features(a, np.ones((3, 3)), np.ones((3, 3)))
        self.assertEqual(used.sum(), 1)
        np.testing.assert_allclose(b[:, 1, 1], [5, 0])
        np.testing.assert_array_equal(b[:, ~used], a[:, ~used])
        lock = np.eye(3, dtype=bool)
        lock[1, 1] = False
        self.assertFalse(steer_features(a, np.ones((3, 3)), np.ones((3, 3)), fixed=lock)[1].any())

    def test_cancelled_vector(self):
        a = np.array([[[-1, 1, -1]]])
        b, used = steer_features(a, np.zeros((1, 3)), np.full((1, 3), .5))
        self.assertFalse(used.any())
        np.testing.assert_array_equal(a, b)

    def test_invalid_inputs(self):
        a = np.ones((1, 1, 3))
        k = np.ones((1, 3))
        m = k > 0
        for second, age, shift in [(-a, k, (0, 0)), (a, k*.5, (0, 0)),
                                   (a, k, (.1, 0)), (a*np.nan, k, (0, 0))]:
            with self.assertRaises(ValueError):
                self.seed(a, second, age, a, m, shift=shift)
        with self.assertRaises(ValueError):
            contact_masks(m, None, m, m, np.ones((1, 3, 2)))
        with self.assertRaises(ValueError):
            steer_features(a, k, k*2)
