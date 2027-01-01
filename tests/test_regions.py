"""Synthetic geometry checks for the optional NumPy helpers."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.helpers.regions import cutout_support, reflected_rows
    from docs.library.helpers.recolor import ellipse


@unittest.skipIf(np is None, "Install NumPy for region checks")
class RegionsTests(unittest.TestCase):
    def test_phase_and_row_boundaries(self):
        y = np.array([-5.5, -1.5, 2.49, 2.5])
        row, phase, x = reflected_rows(3, y, 0, 4, 1.5, 1, 3, 2)
        np.testing.assert_array_equal(row, [-1, 0, 0, 1])
        np.testing.assert_allclose(phase, [-1.5, -1.5, 2.49, -1.5])
        np.testing.assert_allclose(x, [1, 3, 3, 3])

    def test_mirror_both_ends_and_negative_inputs(self):
        col = np.arange(-3, 12)
        _, _, folded = reflected_rows(col, 0, 0, 1, 0, 1, 3, 0)
        np.testing.assert_array_equal(folded, [3, 4, 3, 2, 1, 2, 3, 4, 3, 2, 1, 2, 3, 4, 3])

    def test_variable_pitch_and_grid(self):
        y, x = np.ogrid[:19, :7]
        baseline = 2 + x / 3
        pitch = 5 - x / 4
        row, phase, col = reflected_rows(x, y, baseline, pitch, 1, .5, 4, -.5)
        self.assertEqual(row.shape, (19, 7))
        np.testing.assert_allclose(row * pitch + baseline + phase, np.broadcast_to(y, row.shape))
        self.assertTrue(((phase >= -1) & (phase < pitch - 1)).all())
        self.assertTrue(((col >= .5) & (col <= 4.5)).all())

    def test_mask_excludes_edge_and_protected_interior(self):
        y, x = np.ogrid[:5, :5]
        radius = ellipse(x, y, 2, 2, 2, 2)
        fg = np.ones((5, 5), dtype=bool)
        fg[:, 1] = False
        keep = radius == 0
        support = cutout_support(fg, radius, keep)
        self.assertEqual(int(support.sum()), 5)
        self.assertFalse(support[0, 2])
        self.assertFalse(support[2, 2])
        self.assertTrue(fg[2, 2])
        self.assertFalse(cutout_support(fg, radius, fg).any())

    def test_bad_inputs(self):
        for pitch, width in ((0, 1), (1, 0), (-1, 2), (np.nan, 1), ([2, 0], 1)):
            with self.assertRaises(ValueError):
                reflected_rows(0, 0, 0, pitch, 0, 1, width, 0)
        fg = np.ones((3, 4), dtype=bool)
        for mask, radius in ((fg, -np.ones(fg.shape)), (fg, np.full(fg.shape, np.inf)),
                             (fg, fg[0].astype(float)), (fg.astype(int), np.zeros(fg.shape))):
            with self.assertRaises(ValueError):
                cutout_support(mask, radius, fg)


if __name__ == "__main__":
    unittest.main()

