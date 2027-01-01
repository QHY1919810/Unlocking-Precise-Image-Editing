"""Offline checks for regional color terms on small synthetic arrays."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.helpers.recolor import ellipse, guard_weights, iris_terms


@unittest.skipIf(np is None, "Install NumPy for recolor checks")
class RecolorTests(unittest.TestCase):
    def setUp(self):
        self.src = np.zeros((2, 4, 3), dtype=np.uint8)
        i = np.arange(8).reshape(2, 4)
        self.masks = (i < 3, i == 1, i == 2)

    def test_shear_and_boundary(self):
        y, x = np.ogrid[:5, :7]
        radius = ellipse(x, y, 3, 2, 2, 1, -.5)
        self.assertEqual(radius.shape, (5, 7))
        self.assertEqual(radius[2, 3], 0)
        self.assertEqual(radius[3, 1], 1)
        self.assertEqual(radius[2, 5], 2)
        self.assertEqual(ellipse(np.uint8(0), 2, 3, 2, 3, 1), 1)
        with self.assertRaises(ValueError):
            ellipse(x, y, 0, 0, -1, 1)

    def test_preservation_is_signed_before_squaring(self):
        self.src[:] = 255
        out = np.zeros_like(self.src)
        errors = iris_terms(self.src, out, *self.masks, 0, 0)
        self.assertEqual(errors["hue"].sum(), 0)
        self.assertAlmostEqual(errors["tone"].sum(), 255 ** 2)
        for field, count in (("pupil", 1), ("glint", 1), ("outside", 5)):
            self.assertEqual(errors[field].sum(), count * 255 ** 2)
        self.assertTrue((self.src == 255).all())
        self.assertFalse(out.any())

    def test_color_is_separate_from_tone(self):
        out = self.src.copy()
        out[:] = [4, 12, 3]
        errors = iris_terms(self.src, out, *self.masks, np.full((2, 4), -8), 1)
        self.assertEqual(errors["hue"].sum(), 0)
        self.assertGreater(errors["tone"][0, 0], 0)
        self.assertEqual(errors["tone"][0, 1], 0)
        wrong = iris_terms(self.src, out, *self.masks, -7, 3)
        self.assertEqual(wrong["hue"].sum(), 5)

    def test_protection_outside_and_inside(self):
        iris, pupil, glint = self.masks
        shifted = glint[::-1]
        errors = iris_terms(self.src, self.src + 1, iris, pupil, shifted, 1, 1)
        self.assertEqual(errors["outside"][1, 2], 0)
        self.assertEqual(errors["glint"][1, 2], 1)
        w = guard_weights(iris, pupil, pupil, 2, 3, 5)
        np.testing.assert_array_equal(w[0], [3, 11, 3, 1])

    def test_bad_masks_and_targets(self):
        iris, pupil, glint = self.masks
        for masks in ((iris, pupil, pupil), (glint, pupil, glint),
                      (iris.astype(int), pupil, glint), (iris[:1], pupil, glint)):
            with self.assertRaises(ValueError):
                iris_terms(self.src, self.src, *masks, 0, 0)
        for target in (np.nan, np.inf, [1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                iris_terms(self.src, self.src, *self.masks, target, 0)
        with self.assertRaises(ValueError):
            guard_weights(*self.masks, -1, 2, 3)
        with self.assertRaises(ValueError):
            iris_terms(self.src, self.src[:1], *self.masks, 0, 0)


if __name__ == "__main__":
    unittest.main()

