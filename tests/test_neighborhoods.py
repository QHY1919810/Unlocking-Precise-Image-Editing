import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.neighborhoods import axial_peaks, checked_refresh, local_window


@unittest.skipIf(np is None, "Requires NumPy")
class NeighborhoodTests(unittest.TestCase):
    def test_planning_at_true_boundary(self):
        change = np.zeros((13, 17), bool)
        change[0, 4] = True
        crop, dirty, check = local_window(change, radius=1, alignment=(4, 3))
        self.assertEqual(crop, (slice(0, 4), slice(0, 9)))
        self.assertEqual(dirty.sum(), 6)
        self.assertTrue(dirty[:2, 3:6].all())
        self.assertTrue(check[0, 0])
        self.assertFalse(check[-1].any() or check[:, -1].any())
        self.assertFalse((dirty & check).any())

    def test_two_disjoint_changes(self):
        change = np.zeros((15, 22), bool)
        change[5, 5] = change[8, 14] = True
        crop, dirty, check = local_window(change, radius=2)
        self.assertEqual(dirty.sum(), 50)
        self.assertTrue(check[6, 10])
        base = np.ones((3, 15, 22), np.float32)
        patch = base[(slice(None),) + crop].copy()
        patch[:, dirty] = 7
        patch[:, ~dirty & ~check] = -3
        out = checked_refresh(base, patch, change, radius=2)
        self.assertEqual((out == 7).sum(), 150)
        self.assertFalse((out == -3).any())
        self.assertTrue((base == 1).all())
        patch[0, 6, 10] = np.nextafter(np.float32(1), np.float32(2))
        self.assertIsNone(checked_refresh(base, patch, change, radius=2))

    def test_empty_and_full(self):
        a = np.arange(6.).reshape(1, 2, 3)
        m = np.zeros((2, 3), bool)
        b = checked_refresh(a, None, m, radius=2)
        np.testing.assert_array_equal(b, a)
        self.assertFalse(np.shares_memory(a, b))
        self.assertIsNone(checked_refresh(a, a, ~m, radius=20))
        self.assertIsNone(checked_refresh(a*np.nan, None, m, radius=1))

    def test_pointwise_and_bad_patch(self):
        m = np.eye(3, dtype=bool)
        a = np.ones((1, 3, 3))
        b = a.copy()
        b[:, m] = 2
        np.testing.assert_array_equal(checked_refresh(a, b, m, radius=0), b)
        b[:, m] = np.nan
        self.assertIsNone(checked_refresh(a, b, m, radius=0))
        for bad in (a.astype(np.float32), a[:, :, :-1]):
            with self.assertRaises(ValueError):
                checked_refresh(a, bad, m, radius=0)

    def test_peak_polarity_and_line(self):
        a = np.zeros((7, 7))
        a[2, 2], a[4, 4] = 1, -1
        hi, lo, ok = axial_peaks(a, threshold=2, sharpness=3)
        self.assertEqual(hi[2, 2], .5)
        self.assertEqual(lo[4, 4], .5)
        np.testing.assert_allclose(hi, lo[::-1, ::-1])
        self.assertEqual(ok.sum(), 25)
        a[:, 2] = 1
        hi = axial_peaks(a, threshold=2, sharpness=3)[0]
        self.assertLess(hi[2, 2], .003)

    def test_missing_neighbors(self):
        a = np.ones((5, 5))
        a[2, 2] = 1000
        m = a > 2
        bright, dark, valid = axial_peaks(a, threshold=.5, sharpness=30, excluded=m)
        self.assertEqual(valid.sum(), 4)
        self.assertFalse(bright[~valid].any() or dark[~valid].any())
        self.assertFalse(axial_peaks(a[:1], threshold=.5, sharpness=1)[2].any())

    def test_reject_bad_configuration(self):
        for radius, multiple in [(True, (1, 1)), (-1, (1, 1)), (2, (1, 0)), (1, (2, 1.2))]:
            with self.assertRaises(ValueError):
                local_window(np.eye(5, dtype=bool), radius=radius, alignment=multiple)
        with self.assertRaises(ValueError):
            axial_peaks(np.eye(3), threshold=-1, sharpness=1)
