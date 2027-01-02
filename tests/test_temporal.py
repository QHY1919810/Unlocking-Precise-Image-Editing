import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.temporal import refresh_mask, terminal_prediction


@unittest.skipIf(np is None, "Requires NumPy")
class TemporalTests(unittest.TestCase):
    def test_contact_and_reveal(self):
        motion = np.zeros((6, 10), bool)
        motion[1, 0] = motion[3, 5] = True
        guard = np.zeros((3, 5), bool)
        guard[:, 0] = True
        active, core = refresh_mask(motion, block=2, halo=1, protected=guard)
        self.assertEqual(core.sum(), 2)
        self.assertTrue(active[0, 0])
        self.assertFalse(active[1, 0])
        self.assertFalse(active[:, -1].any())
        self.assertTrue(active[:, 1:4].all())

    def test_large_halo_and_empty(self):
        motion = np.zeros((1, 7), bool)
        self.assertFalse(refresh_mask(motion, block=1, halo=20)[0].any())
        motion[0, 2] = True
        self.assertTrue(refresh_mask(motion, block=1, halo=20)[0].all())
        np.testing.assert_array_equal(refresh_mask(motion, block=1, halo=0)[0], motion)

    def test_full_refresh_after_loss_of_parent(self):
        x = np.arange(12).reshape(2, 2, 3)
        inactive = np.zeros(x.shape[1:], bool)
        out, used = terminal_prediction(x, x + 3, x, inactive, sigma=.25, fresh=x + 3)
        np.testing.assert_allclose(out, .75*x)
        self.assertTrue(used.all())
        self.assertFalse(inactive.any())

    def test_half_pixel_and_preservation(self):
        x = np.array([[[0., 4.], [8., 12.]]])
        base = np.full((1, 4, 4), 10.)
        m = np.ones((4, 4), bool)
        m[:, 2] = False
        a, used = terminal_prediction(x + 1, np.zeros_like(x), np.ones_like(x)*2,
                                      m, sigma=.5, verified_parent=base)
        np.testing.assert_array_equal(a[0], [[10, 11, 10, 14], [12, 13, 10, 16],
                                             [16, 17, 10, 20], [18, 19, 10, 22]])
        np.testing.assert_array_equal(used, m)
        self.assertTrue((base == 10).all())

    def test_multiple_steps(self):
        a = np.zeros((1, 1, 6))
        for i in range(1, 5):
            mask = np.zeros((1, 6), bool)
            mask[0, i-1:i+1] = True
            delta = np.ones_like(a)
            delta[0, 0, i-1] = -1
            a, _ = terminal_prediction(delta, delta*0, delta*0, mask,
                                       sigma=0, verified_parent=a)
        np.testing.assert_array_equal(a.ravel(), [-1, 0, 0, 0, 1, 0])

    def test_invalid_maps(self):
        m = np.zeros((4, 6), bool)
        for b, h in [(0, 1), (True, 1), (3, 0), (1, -1), (2, 1.5)]:
            with self.assertRaises(ValueError):
                refresh_mask(m, block=b, halo=h)
        with self.assertRaises(ValueError):
            refresh_mask(m, block=2, halo=1, protected=m)
        with self.assertRaises(ValueError):
            refresh_mask(m.astype(int), block=2, halo=1)
        a = np.ones((2, 4, 6))
        for args in [{}, dict(fresh=a, verified_parent=a), dict(fresh=a[:1]),
                     dict(fresh=a[:, :2]), dict(verified_parent=a*np.nan)]:
            with self.assertRaises(ValueError):
                terminal_prediction(a, a, a, m, sigma=.1, **args)
        with self.assertRaises(ValueError):
            terminal_prediction(a, a, a, None, sigma=.1, verified_parent=a)
