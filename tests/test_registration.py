"""Offline checks for registration and high-contrast bounds."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.registration import fit_band_swaps, mark_window, quad_grid
    from docs.library.operators.flight import sample_visible


@unittest.skipIf(np is None, "Install NumPy for registration checks")
class RegistrationTests(unittest.TestCase):
    def test_projective_interior(self):
        corners = [[0, 0], [6, 0], [5, 4], [1, 4]]
        grid = quad_grid(corners, (5, 7))
        # The center maps to the intersection of the two diagonals.
        np.testing.assert_allclose(grid[2, 3], [3, 2.4])
        np.testing.assert_allclose(grid[[0, 0, 4, 4], [0, 6, 6, 0]], corners, atol=1e-13)
        shifted = quad_grid(np.array(corners)+1e6, (5, 7))
        np.testing.assert_allclose(shifted-1e6, grid, atol=1e-9)

    def test_mirror_and_fixed_cells(self):
        a = np.arange(30).reshape(1, 5, 6)
        fixed = np.zeros((5, 6), dtype=bool)
        fixed[1:3, 2] = True
        grid = quad_grid([[5, 0], [0, 0], [0, 4], [5, 4]], a.shape[1:])
        result, valid = sample_visible(a, grid, fixed=fixed)
        np.testing.assert_array_equal(valid, ~fixed)
        np.testing.assert_allclose(result, np.where(fixed, a, a[:, :, ::-1]), atol=1e-12)

    def test_reject_bad_geometry(self):
        for corners in ([[0, 0], [1, 0], [1, 1], [1, 1]],
                        [[0, 0], [2, 0], [.2, .2], [0, 2]],
                        [[0, 0], [1, 1], [0, 1], [1, 0]],
                        [[0, 0], [1, 0], [1, 1e-13], [0, 1e-13]]):
            with self.assertRaises(ValueError):
                quad_grid(corners, (4, 5))

    def test_joint_fit_and_transfer(self):
        rng = np.random.default_rng(15)
        a = rng.normal(size=(3, 9, 8))
        rows = [6, 7, 8, 3, 4, 5, 0, 1, 2]
        cols = [0, 1, 4, 5, 2, 3, 6, 7]
        b = a[:, rows, :][:, :, cols]
        y, x, score, runner = fit_band_swaps(a[:2], b[:2], (3, 4))
        np.testing.assert_array_equal(a[2][np.ix_(y, x)], b[2])
        self.assertEqual(score, 0)
        self.assertGreater(runner, 0)

    def test_tie_and_single_axis(self):
        a = np.zeros((1, 3, 6))
        rows, cols, best, second = fit_band_swaps(a, a, (1, 3))
        np.testing.assert_array_equal(rows, np.arange(3))
        np.testing.assert_array_equal(cols, np.arange(6))
        self.assertEqual(best, second)
        a[0, 0, :2] = 1
        b = np.roll(a, 2, axis=2)
        _, _, best, second = fit_band_swaps(a, b, (1, 3))
        self.assertEqual(best, 0)
        self.assertGreater(second, 0)

    def test_bad_bands(self):
        a = np.ones((2, 6, 4))
        for bands in ((1, 1), (2, 3), (5, 1), (0, 1), (True, 2), (2., 1)):
            with self.assertRaises(ValueError):
                fit_band_swaps(a, a, bands)

    def test_light_and_dark_marks(self):
        a = np.ones((6, 8))
        a[1:3, 6:] = .2
        for x in (a, 1-a):
            box = mark_window(x, threshold=.4, padding=(2, 1))
            self.assertEqual(box, (slice(0, 5), slice(5, 8)))
        self.assertIsNone(mark_window(a, threshold=.9))

    def test_mark_validation(self):
        for patch in ([-1], [[np.nan]], [[1.2]]):
            with self.assertRaises(ValueError):
                mark_window(patch, threshold=.5)
        with self.assertRaises(ValueError):
            mark_window([[.5]], threshold=0)

