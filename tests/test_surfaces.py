"""Numerical and failure checks for surface diagnostics and tile merging."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.surfaces import dark_strokes, fold_response, merge_changes


@unittest.skipIf(np is None, "Install NumPy for surface tests")
class SurfaceTests(unittest.TestCase):
    def test_signed_direction_and_boundary(self):
        a = np.array([[0, 3, 0], [0, 3, 0]])
        m = np.ones_like(a)
        d = fold_response(a, m, inner=(1, 0), outer=(1, 1), min_support=.1)
        np.testing.assert_allclose(d, [[-1.5, 2, -1.5]]*2)
        d = fold_response(a, m, inner=(0, 1), outer=(1, 1), min_support=.1)
        self.assertFalse(d.any())

    def test_confidence_and_sparse_support(self):
        m = [[1, .5, 0]]
        args = dict(inner=(0, 0), outer=(0, 1), min_support=.2)
        d = fold_response([[1, 4, 20]], m, **args)
        np.testing.assert_allclose(d, [[-1, 1, 0]])
        args["min_support"] = .6
        d = fold_response([[1, 4, -70]], m, **args)
        np.testing.assert_allclose(d, [[-1, 0, 0]])

    def test_dark_mark_and_exclusion(self):
        args = dict(peak=(0, 1), smooth=(0, 1))
        m = [[1, 1, 1, 0]]
        d = dark_strokes([[4, -1, 4, 100]], m, **args)
        np.testing.assert_allclose(d, [[0, 5, 0, 0]])
        self.assertFalse(dark_strokes([[3]], [[0]], **args).any())
        self.assertFalse(dark_strokes([[2]], [[1]], **args).any())

    def test_smoothing_and_clipping(self):
        a = [[1, 1, 7, 1, 1]]
        m = np.ones_like(a)
        d = dark_strokes(a, m, peak=(0, 1), smooth=(0, 1))
        np.testing.assert_allclose(d, [[3, 4, 0, 4, 3]])

    def test_weighted_overlap(self):
        left = (0, 0, [[[1, 2]]], [[1, .5]])
        right = (0, 1, [[[5, 9]]], [[1, 1]])
        mask = [[1, .5, 0]]
        for tiles in ([left, right], [right, left]):
            d, mass = merge_changes(iter(tiles), mask, min_weight=.2)
            np.testing.assert_allclose(d, [[[1, 2, 0]]])
            np.testing.assert_allclose(mass, [[1, 1.5, 1]])

    def test_no_silent_holes(self):
        tile = (0, 0, [[[5]]], [[.1]])
        with self.assertRaises(ValueError):
            merge_changes([tile], [[1, 1]], min_weight=.1)
        with self.assertRaises(ValueError):
            merge_changes([tile], [[1, 0]], min_weight=.2)
        d, _ = merge_changes([tile], [[1, 0]], min_weight=.1)
        np.testing.assert_allclose(d, [[[5, 0]]])

    def test_invalid_tiles(self):
        tile = (0, 0, [[[5]]], [[1]])
        for bad in ([], [tile, (0, 0, [[[1]], [[2]]], [[1]])],
                    [(0, 0, [[[1]]], [[-1]])], [(0, 0, [[[1]]], [[np.nan]])],
                    [(0, 1, *tile[2:])], [(-1, 0, *tile[2:])], [(False, 0, *tile[2:])]):
            with self.assertRaises(ValueError):
                merge_changes(bad, [[1]], min_weight=.1)

    def test_invalid_measurements(self):
        for small, big in [((1, 2), (2, 1)), ((1, 1), (1, 1)), ((0, 0), (1, .5))]:
            with self.assertRaises(ValueError):
                fold_response([[1]], [[1]], inner=small, outer=big, min_support=.2)
        for m in ([[.5]], [[-1]], [[1, 1]]):
            with self.assertRaises(ValueError):
                dark_strokes([[2]], m, peak=(1, 1), smooth=(0, 0))

