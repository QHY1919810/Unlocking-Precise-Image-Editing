"""Check global coordinates, bicubic sampling and material protection."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.texture import shared_texture, texture_weights


@unittest.skipIf(np is None, "Install NumPy for texture checks")
class TextureTests(unittest.TestCase):
    def test_overlapping_boxes_and_mixed_grids(self):
        rng = np.random.default_rng(8)
        fields = [rng.normal(size=shape) for shape in [(3, 7), (1, 2), (31, 51)]]
        originals = [a.copy() for a in fields]

        def crop(box):
            return shared_texture(fields, [.7, -.1, .2], (19, 23), box)

        whole = crop((0, 0, 23, 19))
        first = crop((0, 0, 17, 13))
        second = crop((5, 3, 23, 19))
        np.testing.assert_array_equal(first[3:, 5:], second[:10, :12])
        np.testing.assert_array_equal(second, whole[3:, 5:])
        for a, b in zip(fields, originals):
            np.testing.assert_array_equal(a, b)

    def test_identity_and_singletons(self):
        a = np.arange(15).reshape(3, 5)
        actual = shared_texture([a], [1], (3, 5), (0, 0, 5, 3))
        np.testing.assert_array_equal(actual, a)
        constant = shared_texture([[[3]]], [.5], (13, 27), (7, 9, 20, 12))
        np.testing.assert_allclose(constant, 1.5, rtol=0, atol=2e-15)

    def test_half_pixel_and_replicated_edges(self):
        # A step at the center overshoots outside the two source centers.
        row = shared_texture([[[0, 1]]], [1], (1, 4), (0, 0, 4, 1))
        np.testing.assert_allclose(row, [[-.10546875, .2265625, .7734375, 1.10546875]])
        column = shared_texture([[[0], [1]]], [1], (4, 1), (0, 0, 1, 4))
        np.testing.assert_allclose(column, row.T)

    def test_large_canvas_small_tile(self):
        n = 10**7
        result = shared_texture([[[1, 2]]], [1], (n, n), (n-3, n-2, n, n))
        self.assertEqual(result.shape, (2, 3))
        # At a half-step beyond the last center the outer lobe adds 3/32.
        np.testing.assert_allclose(result, 2 + 3/32, atol=1e-6)

    def test_material_limits_and_finite_extremes(self):
        a = np.array([[-1e300, 0., 1e300, .5]])
        m = np.array([[.5, .8, .7, 0.]])
        with np.errstate(all="raise"):
            w = texture_weights(a, m, threshold=0, slope=1e20, floor=.2)
        np.testing.assert_allclose(w, [[.1, .48, .7, 0]])
        w = texture_weights(a, m > 0, threshold=0, slope=1)
        np.testing.assert_allclose(w, [[0, .5, 1, 0]])

    def test_invalid_inputs(self):
        a = np.arange(4).reshape(2, 2)
        for box in [(0, 0, 3, 2), (-1, 1, 1, 2), (0, 1, 1, 1), (0, 0, 1.5, 2), None]:
            with self.assertRaises(ValueError):
                shared_texture([a], [1], (2, 2), box)
        for fields, gains in [([], []), ([a], []), ([a], [np.inf]), ([a[0]], [1])]:
            with self.assertRaises(ValueError):
                shared_texture(fields, gains, (2, 2), (0, 0, 1, 1))
        for mask, gain, floor in [(a, 1, 0), (a/3, 0, 0), (a/3, 1, 2),
                                  (a/3, np.nan, .1), (a[:1]/3, 1, 0)]:
            with self.assertRaises(ValueError):
                texture_weights(a, mask, threshold=.5, slope=gain, floor=floor)


if __name__ == "__main__":
    unittest.main()
