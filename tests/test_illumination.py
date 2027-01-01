"""Regression checks for the optional single-scene lighting operators."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.illumination import (
        aperture_spill, highlight_residual, reference_direction,
    )


@unittest.skipIf(np is None, "Install NumPy for lighting checks")
class LightingTests(unittest.TestCase):
    def test_direction_support_and_protected_surface(self):
        pane = np.array([[0., 0., 1., 0., 0.]])
        surface = np.ones_like(pane)
        surface[0, 0] = 0
        lit = aperture_spill(pane, surface, (4, 0), [1, 2], [3, 1])
        np.testing.assert_allclose(lit, [[0, .75, 0, 0, 0]])
        reverse = aperture_spill(pane, surface, (0, 0), [1, 2], [3, 1])
        np.testing.assert_allclose(reverse, [[0, 0, 0, .75, .25]])
        # From x=0 the opening is beyond the light. From x=3 it is in front.
        middle = aperture_spill(pane, np.ones_like(pane), (1, 0), [1, 2], [3, 1])
        np.testing.assert_allclose(middle, [[0, 0, 0, .75, .25]])

    def test_fractional_samples_and_missing_taps(self):
        pane = np.array([[0., 1.], [1., 0.]])
        surface = np.full_like(pane, .5)
        # First probe reaches the center. The second lies outside the grid.
        lit = aperture_spill(pane, surface, (4, 4), [np.sqrt(.5), 3], [1, 1])
        self.assertAlmostEqual(lit[0, 0], .125)
        self.assertEqual(lit[1, 0], 0)
        self.assertEqual(lit[1, 1], 0)

    def test_weighted_direction_and_exclusion(self):
        a = np.array([[[5., 1., 0.]], [[3., 1., 0.]], [[1., 1., 1.]]])
        p, n = [[.25, .75, 0]], [[0, 0, 1]]
        raw = reference_direction(a, p, n, min_norm=.01)
        np.testing.assert_allclose(raw, [.8, .6, 0])
        v = reference_direction(a, p, n, exclude=[5, 0, 0], min_norm=.01)
        np.testing.assert_allclose(v, [0, 1, 0])
        with self.assertRaises(ValueError):
            reference_direction(a, p, n, exclude=raw, min_norm=.01)

    def test_axis_sign_cap_and_clipped_windows(self):
        a = np.array([[[6., 0., 0.], [0., 1., 0.]], [[1., 3., 4.], [3., 2., 5.]]])
        saved = a.copy()
        region = np.array([[.5, 1, 0], [1, 0, 1]])
        lit = highlight_residual(a, [2, 0], region, radii=(0, 1), limit=2)
        np.testing.assert_allclose(lit[0], [[1, 0, 0], [0, 0, 0]])
        self.assertFalse(lit[1].any())
        dark = highlight_residual(a, [-1, 0], region, radii=(0, 1), limit=5)
        np.testing.assert_allclose(dark[0], [[0, -2, 0], [-.5, 0, -.5]])
        np.testing.assert_array_equal(saved, a)

    def test_rectangular_windows_against_loop(self):
        rng = np.random.default_rng(39)
        a = rng.normal(size=(3, 7, 11))
        axis = np.array([.6, -.8, 0.])
        region = rng.uniform(size=(7, 11))
        expected = np.empty_like(a)
        for y, x in np.ndindex(region.shape):
            patch = a[:, max(y-2, 0):y+3, max(x-1, 0):x+2]
            d = axis @ (a[:, y, x] - patch.mean((1, 2)))
            expected[:, y, x] = axis * region[y, x] * np.clip(d, 0, .9)
        actual = highlight_residual(a, axis, region, radii=(2, 1), limit=.9)
        np.testing.assert_allclose(actual, expected, atol=1e-13)

    def test_invalid_inputs(self):
        mask = np.ones((2, 3))
        a = mask[None]
        for spans, weights in [([0], [1]), ([1], [-1]), ([1], [0]), ([1], [1, 2])]:
            with self.assertRaises(ValueError):
                aperture_spill(mask, mask, (0, 1), spans, weights)
        for bad in [mask*0, mask*np.nan, mask*2, mask[:, :1]]:
            with self.assertRaises(ValueError):
                reference_direction(a, bad, mask, min_norm=.1)
        with self.assertRaises(ValueError):
            reference_direction(a, mask, mask, min_norm=.1)
        for radii in [(0, 0), (-1, 1), (1., 1.), (3,)]:
            with self.assertRaises(ValueError):
                highlight_residual(a, [1], mask, radii=radii, limit=1)
        with self.assertRaises(ValueError):
            highlight_residual(a, [0], mask, radii=(1, 1), limit=1)


if __name__ == "__main__":
    unittest.main()
