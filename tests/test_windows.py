"""Offline checks for occlusions and texture windows."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.windows import (
        block_detail, bridge_columns, pane_weights, window_union,
    )


@unittest.skipIf(np is None, "requires NumPy")
class WindowTests(unittest.TestCase):
    def test_union_overlap_and_protection(self):
        y, x = np.indices((7, 10))
        boxes = [(2, 2, 4, 4), (6, 2, 8, 4)]
        m = window_union(x, y, boxes, feather=2, fixed=x == 7)
        np.testing.assert_array_equal(m[2], [0, .5, 1, 1, 1, .5, 1, 0, 1, .5])
        self.assertEqual(m[1, 1], .5)
        np.testing.assert_array_equal(m, window_union(x, y, boxes*2, feather=2, fixed=x == 7))

    def test_nonuniform_coordinates(self):
        x = np.array([[0, .25, 1, 2]])
        y = np.zeros_like(x)
        a = window_union(x, y, [[1, -1, 2, 1]], feather=1)
        np.testing.assert_array_equal(a, [[0, .15625, 1, 1]])
        for box in [[[0, 0, 1, 0]], [[2, 2, 1, 3]], [1, 2, 3, 4]]:
            with self.assertRaises(ValueError):
                window_union(x, y, box, feather=1)

    def test_pane_product(self):
        d = np.array([[[-2, 0, 1, 1, 1]], [[3, 0, 2, 2, 2]]])
        cover = np.array([[[0, 0, .5, 1, 0]], [[0, 0, .25, 0, 0]]])
        w = pane_weights(d, [2, 4], obstacles=cover, fixed=d[0] == -2)
        np.testing.assert_array_equal(w, [[0, .25, .375, 0, 1]])
        self.assertEqual(pane_weights(d, [2, 4], fixed=d[0] == 1)[0, -1], 0)

    def test_invalid_pane(self):
        d = np.ones((2, 2, 3))
        for widths, cover in [([1], None), ([1, 0], None), ([1, 1], -d), ([1, 1], d[:, :, :2])]:
            with self.assertRaises(ValueError):
                pane_weights(d, widths, obstacles=cover)

    def test_bridge_two_sided_only(self):
        a = np.array([[[9, 0, 9, 9, 6, 9, 8, 9], [9, 9, 0, 9, 9, 9, 8, 9]]])
        out, filled = bridge_columns(a, a[0] == 9, max_gap=2)
        np.testing.assert_array_equal(out[0, 0], [9, 0, 2, 4, 6, 7, 8, 9])
        np.testing.assert_array_equal(out[0, 1], a[0, 1])
        self.assertEqual(filled.sum(), 3)

    def test_bridge_cannot_recover_an_isolated_mark(self):
        reference = np.array([[[1, 1, 0, 1, 1]]])
        out, filled = bridge_columns(reference, reference[0] == 0, max_gap=1)
        self.assertTrue(filled[0, 2])
        self.assertEqual(out[0, 0, 2], 1)
        self.assertNotEqual(out[0, 0, 2], reference[0, 0, 2])

    def test_bridge_blocks_locked_neighbors_and_interiors(self):
        y, x = np.indices((3, 8))
        a = np.stack([x, y])
        holes = (x >= 2) & (x <= 5)
        lock = ((x == 1) & (y == 0)) | ((x == 3) & (y == 1)) | ((x == 6) & (y == 2))
        result, valid = bridge_columns(a, holes, max_gap=4, fixed=lock)
        np.testing.assert_array_equal(result, a)
        self.assertFalse(valid.any())
        with self.assertRaises(ValueError):
            bridge_columns(a, holes, max_gap=1.5)

    def test_detail_partial_and_empty(self):
        y, x = np.indices((3, 5))
        a = np.stack([x, y])
        rms, n = block_detail(a, [0, 1], block=(2, 3), radius=1, floor=.01,
                              excluded=(x >= 3) & (y == 2))
        np.testing.assert_array_equal(n, [[6, 4], [3, 0]])
        self.assertEqual(rms[1, 1], 0)
        full, n = block_detail(a, [0, 1], block=(2, 3), radius=1, floor=.01)
        np.testing.assert_allclose(full**2, [[.135, .135], [.26, .26]])
        np.testing.assert_array_equal(n, [[6, 4], [3, 2]])

    def test_excluded_values_cannot_leak(self):
        y, x = np.indices((5, 6))
        a = np.stack([x, y]).astype(float)
        guard = (x == 2) | (y == 1)
        kw = dict(block=(3, 3), radius=1, floor=.01, excluded=guard)
        before, n = block_detail(a, [1, .5], **kw)
        a[:, guard] = 1e12
        after, _ = block_detail(a, [1, .5], **kw)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(n.sum(), (~guard).sum())
        empty, n = block_detail(a, [1, 1], block=(9, 9), radius=1, floor=1, excluded=x >= 0)
        self.assertFalse(empty.any() or n.any())

    def test_bad_detail_parameters(self):
        a = np.ones((2, 3, 4))
        for axis, size, r in [([0, 0], (2, 2), 1), ([1], (2, 2), 1),
                              ([1, 2], (0, 1), 1), ([1, 2], (2, 2), 0)]:
            with self.assertRaises(ValueError):
                block_detail(a, axis, block=size, radius=r, floor=.1)

