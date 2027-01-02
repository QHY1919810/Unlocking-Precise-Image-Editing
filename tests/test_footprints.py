"""Tests for strip, cell and reference footprints."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.footprints import (
        affine_coverage, section_weights, soften_reference,
    )


@unittest.skipIf(np is None, "requires NumPy")
class FootprintTests(unittest.TestCase):
    def test_sections_and_open_bottom(self):
        y, x = np.indices((5, 7))
        s = [(1, 1, 5), (3, 3, 5), (4, 1, 4)]
        out = section_weights(x, y, s, width=2, fixed=(x == 4) & (y == 3))
        np.testing.assert_array_equal(out[2], [0, 0, .5, 1, 1, .5, 0])
        np.testing.assert_array_equal(out[3], [0, 0, 0, .5, 0, .5, 0])
        self.assertFalse(out[[0, 4]].any())

    def test_thin_section_and_invalid_knots(self):
        y, x = np.indices((2, 3))
        out = section_weights(x, y, [[0, 1, 1], [2, 1, 1]], width=1)
        np.testing.assert_array_equal(out[:, 1], .5)
        for sections in [[[0, 1, 2]], [[0, 0, 1], [0, 0, 2]], [[0, 2, 1], [1, 0, 1]]]:
            with self.assertRaises(ValueError):
                section_weights(x, y, sections, width=2)

    def test_identity_and_quarter_turn(self):
        a = np.array([[1, 0, 1], [0, 1, 0]], bool)
        cover, support = affine_coverage(a, a.shape, [[1, 0, 0], [0, 1, 0]], samples=3)
        np.testing.assert_array_equal(cover, a)
        np.testing.assert_array_equal(support, 1)
        cover, support = affine_coverage(a, (3, 2), [[0, 1, 0], [-1, 0, 2]], samples=2)
        np.testing.assert_array_equal(cover, np.rot90(a, -1))
        np.testing.assert_array_equal(support, 1)

    def test_fractional_border_and_exclusions(self):
        a = np.array([[True, True, False]])
        m = [[1, 0, -.25], [0, 1, 0]]
        cover, support = affine_coverage(a, (1, 4), m, samples=4,
                                         excluded=[[False, True, False]],
                                         fixed=[[False, False, False, True]])
        np.testing.assert_array_equal(cover, [[.75, .25, 0, 0]])
        np.testing.assert_array_equal(support, [[.75, .25, .75, 0]])

    def test_area_and_sampling_alias(self):
        y, x = np.indices((4, 8))
        mark = x == 2
        m = [[4, 0, 0], [0, 4, 0]]
        coarse, _ = affine_coverage(mark, (1, 2), m, samples=1)
        fine, _ = affine_coverage(mark, (1, 2), m, samples=4)
        np.testing.assert_array_equal(coarse, [[1, 0]])
        np.testing.assert_array_equal(fine, [[.25, 0]])

    def test_bad_affine(self):
        src = np.ones((3, 4), bool)
        m = np.eye(2, 3)
        for a, grid, n in [(src, m, 0), (src, m, True), (src, m[:, :2], 1),
                            (src*1., m, 1), (src, m*np.nan, 1)]:
            with self.assertRaises(ValueError):
                affine_coverage(a, (2, 2), grid, samples=n)

    def test_smoothing_uses_immutable_reference(self):
        a = np.array([[[0., 9, 0]]])
        masks = np.array([[[.25, .8, 0]], [[.25, .8, 0]]])
        out, effective = soften_reference(a, masks, radius=1, gain=.5)
        np.testing.assert_allclose(effective, [[.25, .5, 0]])
        np.testing.assert_allclose(out, [[[1.125, 6, 0]]])
        np.testing.assert_array_equal(a, [[[0, 9, 0]]])
        restored, _ = soften_reference(a, masks, radius=1, gain=0)
        np.testing.assert_array_equal(a, restored)

    def test_fixed_donors_and_degenerate_support(self):
        a = np.array([[[2, 10, 2]]])
        masks = np.ones_like(a)
        for lock in [a[0] == 10, a[0] > 0]:
            out, strength = soften_reference(a, masks, radius=2, gain=1, fixed=lock)
            np.testing.assert_array_equal(a, out)
            self.assertFalse(strength[lock].any())
        with self.assertRaises(ValueError):
            soften_reference(a, masks, radius=0, gain=1)
        with self.assertRaises(ValueError):
            soften_reference(a, masks*2, radius=1, gain=.5)
