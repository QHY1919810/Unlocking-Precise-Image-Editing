"""Numerical regressions for the optional NumPy linkage operators."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.linkage import fill_vacancies, link_grid, move_linkage


@unittest.skipIf(np is None, "Install NumPy for linkage checks")
class LinkageTests(unittest.TestCase):
    def test_rotation_length_change_width_and_caps(self):
        grid, alpha = link_grid((10, 11), [(2, 3), (5, 3)], [(7, 2), (7, 8)],
                                radius=1, feather=1)
        np.testing.assert_allclose(grid[2, 7], [2, 3])
        np.testing.assert_allclose(grid[8, 7], [5, 3])
        np.testing.assert_allclose(grid[5, 6], [3.5, 4])
        np.testing.assert_allclose(grid[9, 7], [6, 3])
        np.testing.assert_allclose(alpha[5, 5:10], [0, .5, 1, .5, 0])
        self.assertEqual(alpha[9, 7], .5)

    def test_fill_uses_synchronous_shells_without_wrapping(self):
        a = np.array([[[99., 99., 7., 99., 1.]]])
        holes = a[0] == 99
        first, pending = fill_vacancies(a, holes, steps=1)
        np.testing.assert_array_equal(first, [[[99., 7., 7., 4., 1.]]])
        np.testing.assert_array_equal(pending, [[1, 0, 0, 0, 0]])
        final, pending = fill_vacancies(a, holes, steps=2)
        np.testing.assert_array_equal(final, [[[7., 7., 7., 4., 1.]]])
        self.assertFalse(pending.any())
        self.assertTrue(holes[0, 0])

    def test_filled_does_not_imply_correct_texture(self):
        # On a checkerboard, every adjacent donor has the opposite value.
        a = (np.indices((5, 5)).sum(0) % 2)[None]
        holes = np.zeros((5, 5), dtype=bool)
        holes[2, 2] = True
        out, pending = fill_vacancies(a, holes, steps=1)
        self.assertFalse(pending.any())
        self.assertEqual(out[0, 2, 2], 1)
        self.assertEqual(a[0, 2, 2], 0)

    def test_blocked_donors_and_empty_support(self):
        a = np.array([[[2., 5., 100., 9.]]])
        lock = np.array([[False, False, True, False]])
        out, pending = fill_vacancies(a, a[0] != 9, steps=10, protected=lock)
        np.testing.assert_array_equal(out, a)
        np.testing.assert_array_equal(pending, [[1, 1, 0, 0]])

    def test_joint_priority_and_source_not_overwritten(self):
        a = np.zeros((1, 9, 9))
        a[0, 1, 1:6] = [2, 3, 4, 5, 6]
        a[0, 1:6, 5] = [6, 7, 8, 9, 10]
        a[0, 6, 6] = 11
        old = a.copy()
        p = [(1, 1), (5, 1), (5, 5), (6, 6)]
        q = [(5, 1), (5, 5), (1, 5), (3, 5)]
        out, pending = move_linkage(a, p, q, [(0, 1, .4), (1, 2, .4)],
                                    joints=[(3, .4)], vacant=a[0] > 0, steps=3)
        np.testing.assert_array_equal(out[0, 1:6, 5], [2, 3, 4, 5, 6])
        np.testing.assert_array_equal(out[0, 5, 1:6], [10, 9, 11, 7, 6])
        np.testing.assert_array_equal(a, old)
        self.assertFalse(pending.any())
        self.assertEqual(out[0, 1, 1], 0)

    def test_hidden_tap_and_protected_destination(self):
        a = np.arange(40).reshape(1, 5, 8)
        guard = np.zeros((5, 8), dtype=bool)
        guard[1, 2] = guard[3, 4] = True
        out, pending = move_linkage(a, [(1.5, 1), (5.5, 1)], [(1, 3), (5, 3)],
                                    [(0, 1, .4)], vacant=None, steps=0, protected=guard)
        np.testing.assert_array_equal(pending[3], [0, 1, 1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(out[:, guard | pending], a[:, guard | pending])
        self.assertEqual(out[0, 3, 3], 11.5)

    def test_invalid_source_retains_pending_until_covered(self):
        a = np.arange(25).reshape(1, 5, 5)
        p = [(-2, 0), (0, 0), (3, 3)]
        q = [(1, 1), (3, 1), (2, 1)]
        opts = dict(vacant=None, steps=0)
        out, pending = move_linkage(a, p, q, [(0, 1, .4)], joints=[(2, .4)], **opts)
        self.assertTrue(pending[1, 1])
        self.assertFalse(pending[1, 2])
        self.assertEqual(out[0, 1, 2], 18)
        self.assertEqual(out[0, 1, 1], a[0, 1, 1])

    def test_identity_near_protected_neighbors_is_exact(self):
        a = np.arange(24*26).reshape(1, 24, 26)
        p = [(2, 2), (20, 11)]
        guard = np.zeros(a.shape[1:], dtype=bool)
        guard[::2, ::2] = True
        out, pending = move_linkage(a, p, p, [(0, 1, 5)], protected=guard,
                                    vacant=None, steps=0)
        self.assertFalse(pending.any())
        np.testing.assert_array_equal(out, a)

    def test_invalid_geometry(self):
        p = [(0, 0), (2, 1)]
        a = np.ones((1, 3, 4))
        for bad in [[(1, 2)]*2, [(0, 1), (2, np.inf)], [1, 2]]:
            with self.assertRaises(ValueError):
                link_grid((3, 4), p, bad, radius=1)
        for link in [[(-1, 1, 1)], [(0, 2, 1)], [(0, 0, 1)], [(0, 1, 0)]]:
            with self.assertRaises(ValueError):
                move_linkage(a, p, p, link, vacant=None, steps=1)
        with self.assertRaises(ValueError):
            fill_vacancies(a, a[0], steps=2)
        with self.assertRaises(ValueError):
            fill_vacancies(a, None, steps=-1)


if __name__ == "__main__":
    unittest.main()
