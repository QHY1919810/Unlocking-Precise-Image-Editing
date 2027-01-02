import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.probes import boundary_rows, packed_counts


@unittest.skipIf(np is None, "Requires NumPy")
class ProbeTests(unittest.TestCase):
    def test_straddling_and_repeated_mask(self):
        a = np.zeros((4, 6), bool)
        a[1:3, 2:4] = True
        b = a.copy()
        b[0, 0] = True
        counts = packed_counts(iter([a, b, a]), block=(2, 3))
        np.testing.assert_array_equal(counts, [[2, 1], [1, 1]])
        self.assertEqual(a.sum(), 4)
        self.assertEqual(counts.sum(), (a | b).sum())

    def test_partial_shell_and_byte_remainder(self):
        a = np.zeros((3, 3), bool)
        a[1, 1] = True
        ids, depth, cost = boundary_rows(a, radius=1, row_bytes=5, budget_bytes=14)
        np.testing.assert_array_equal(ids, [2, 7])
        np.testing.assert_array_equal(depth, [1, 1])
        self.assertEqual(cost, 10)
        self.assertEqual(a.sum(), 1)

    def test_exact_midpoint_on_integer_boundary(self):
        for count, capacity in ((126, 13), (124, 29)):
            a = (np.arange(2*count) % 2 == 0)[None, :]
            ids, _, _ = boundary_rows(a, radius=1, row_bytes=1, budget_bytes=capacity)
            self.assertEqual(ids[capacity//2], count + 1)

    def test_priority_and_sorted_distances(self):
        a = np.array([[False, False, False, True, False, False, False]])
        ids, depth, cost = boundary_rows(a, radius=100, row_bytes=3, budget_bytes=12)
        np.testing.assert_array_equal(ids, [1, 2, 4, 5])
        np.testing.assert_array_equal(depth, [2, 1, 1, 2])
        self.assertEqual(cost, 12)

    def test_edges_no_wrap(self):
        a = np.zeros((4, 5), bool)
        a[0, 0] = True
        ids, depth, _ = boundary_rows(a, radius=1, row_bytes=1, budget_bytes=2**45)
        np.testing.assert_array_equal(ids, [1, 5, 6])
        np.testing.assert_array_equal(depth, [1, 1, 1])

    def test_no_candidates(self):
        a = np.eye(3, dtype=bool)
        for m, r, b in ((a, 0, 50), (a, 3, 4), (a & False, 3, 50), (a | True, 3, 50)):
            ids, depth, cost = boundary_rows(m, radius=r, row_bytes=5, budget_bytes=b)
            self.assertEqual((len(ids), len(depth), cost), (0, 0, 0))

    def test_invalid(self):
        a = np.eye(4, dtype=bool)
        for masks in ([], [a, a[:1]], [a.astype(float)], [a[:0]]):
            with self.assertRaises(ValueError):
                packed_counts(masks, block=(1, 1))
        for block in ((1, 3), (True, 2), (0, 2), (1,)):
            with self.assertRaises(ValueError):
                packed_counts([a], block=block)
        for params in ((-1, 1, 1), (1, 0, 1), (1, 1, -1), (1.5, 2, 4), (1, True, 1)):
            with self.assertRaises(ValueError):
                boundary_rows(a, radius=params[0], row_bytes=params[1], budget_bytes=params[2])
