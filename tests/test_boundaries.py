"""Panel, stripe and tiled overlap checks."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.boundaries import (
        overlap_error, panel_grid, stripe_weights, tile_taper,
    )


@unittest.skipIf(np is None, "Install NumPy for boundary tests")
class BoundaryTests(unittest.TestCase):
    def test_panel_motion_and_fixed_frame(self):
        args = dict(shape=(13, 15), center=(7, 6), half_size=(5, 4),
                    inset=(1, 1), feather=2)
        grid, alpha, clipped = panel_grid(angle=90, drop=1, **args)
        _, original, _ = panel_grid(angle=0, drop=0, **args)
        np.testing.assert_array_equal(alpha, original)
        np.testing.assert_allclose(grid[6, 9], [7, 7])
        np.testing.assert_allclose(grid[6, 3], [7, 3])
        self.assertTrue(clipped[6, 3])
        self.assertFalse(clipped[0, 0])
        self.assertEqual(alpha[2, 2], .25)

    def test_bad_panel(self):
        for center, pad in (((1, 1), (0, 0)), ((4, 4), (0, 3))):
            with self.assertRaises(ValueError):
                panel_grid((9, 9), center, (3, 3), angle=0, drop=0, inset=pad, feather=1)

    def test_stripe_separation_and_mask(self):
        x = np.arange(9)[None]
        region = (x != 2).astype(float)
        a, b, sep = stripe_weights(x, region, [1, 3], [5, 7], width=1)
        self.assertAlmostEqual(a.sum(), 1.)
        self.assertAlmostEqual(b.sum(), 1.)
        self.assertEqual(a[0, 2]+b[0, 2], 0.)
        self.assertAlmostEqual(sep, 1-np.minimum(a, b).sum())
        expected = region*(np.exp(-(x-1.)**2) + np.exp(-(x-3.)**2))
        np.testing.assert_allclose(a, expected/expected.sum())
        self.assertGreater(sep, stripe_weights(x, region, [1, 3], [5, 7], width=3)[2])
        self.assertEqual(stripe_weights(x, region, [1], [1], width=1)[2], 0.)

    def test_empty_or_invisible_stripes(self):
        for levels in ([], [100], [np.nan]):
            with self.assertRaises(ValueError):
                stripe_weights([[0]], [[1]], levels, [0], width=1)

    def test_taper_has_no_canvas_fade(self):
        left = tile_taper((4, 10), (0, 4, 0, 7), margin=0, width=3)
        right = tile_taper((4, 10), (0, 4, 3, 10), margin=0, width=3)
        np.testing.assert_array_equal(left[:, :3], 1.)
        np.testing.assert_array_equal(right[:, -3:], 1.)
        np.testing.assert_allclose(left[:, 3:]+right[:, :4], 1.)
        corner = tile_taper((7, 7), (1, 6, 1, 6), margin=.5, width=2)
        self.assertEqual(corner[1, 1], .0625)

    def test_weighted_pair_rms(self):
        values = [np.array(v, dtype=float) for v in ((0, 2), (4, 0), (-1, 5))]
        weights = [1., .25, .5]
        tiles = [(0, 0, v[:, None, None], [[w]]) for v, w in zip(values, weights)]
        err, mass = overlap_error(tiles, (1, 2))
        self.assertEqual(mass[0, 0], .875)
        self.assertEqual(mass[0, 1], 0.)
        expected = (.25*10 + .5*5 + .125*25)/.875
        self.assertAlmostEqual(err[0, 0]**2, expected)
        reverse, _ = overlap_error(reversed(tiles), (1, 2))
        np.testing.assert_allclose(reverse, err)

    def test_offset_mask_and_singleton(self):
        a = np.full((1, 2, 4), 1e8)
        b = a+.25
        mask = np.ones((2, 4))
        mask[0, 0] = 0
        b[:, 0, 0] = -100
        err, pairs = overlap_error([(0, 0, a, mask), (1, 2, b, mask)], (3, 6))
        self.assertEqual(np.count_nonzero(pairs), 1)
        self.assertEqual(err[1, 3], .25)
        np.testing.assert_array_equal(err[pairs == 0], 0.)

    def test_agreement_cannot_detect_shared_bias(self):
        tile = (0, 0, [[[20.]]], [[1.]])
        error, mass = overlap_error([tile, tile], (1, 1))
        self.assertEqual(error.item(), 0.)
        self.assertEqual(mass.item(), 1.)

    def test_bad_tiles(self):
        for bounds in ((0, 0, 0, 1), (0, 3, 0, 4), (-1, 1, 0, 2)):
            with self.assertRaises(ValueError):
                tile_taper((3, 3), bounds, margin=0, width=1)
        tile = (0, 0, [[[1.]]], [[1.]])
        for inputs in ([], [(1, 0, *tile[2:])], [tile, (0, 0, [[[1]], [[2]]], [[1]])],
                       [(0, 0, [[[1]]], [[-1]])]):
            with self.assertRaises(ValueError):
                overlap_error(inputs, (1, 1))

