import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.rowcheck import compare_rows


@unittest.skipIf(np is None, "Requires NumPy")
class RowTests(unittest.TestCase):
    def setUp(self):
        self.site = dict(lineage="pair", weights="v1", operation="linear",
                         stage="input", branch="a", step=2, block=0,
                         layout="grid", schedule="s", backend="cpu", conditioning="c")
        self.bits = np.array([[0], [1]], np.uint16)

    def compare(self, left, a, right, b, site=None, size=10):
        return compare_rows(left, a, right, b, grid_size=size, reference_site=self.site,
                            current_site=self.site if site is None else site)

    def test_partial_permutation(self):
        a = np.array([[3, 4], [5, 6], [7, 8]], np.uint16)
        b = np.array([[5, 6], [7, 9], [3, 4]], np.uint16)
        out = self.compare([8, 6, 0], a, [6, 0, 3], b)
        self.assertEqual({k: v.tolist() for k, v in out.items()},
                         dict(exact=[6], different=[0], nonfinite=[],
                              reference_only=[8], current_only=[3]))

    def test_finite_bits_and_signed_zero(self):
        ids = np.arange(6)
        a = np.array([0, 0x7f80, 0xff81, 0, 0x8001, 0x7f7f], np.uint16)[:, None]
        b = np.array([0x8000, 0x7f80, 1, 0xff80, 0x8001, 0x7f7f], np.uint16)[:, None]
        out = self.compare(ids, a, ids, b)
        np.testing.assert_array_equal(out["nonfinite"], [1, 2, 3])
        np.testing.assert_array_equal(out["different"], [0])
        np.testing.assert_array_equal(out["exact"], [4, 5])

    def test_absent_samples(self):
        a = self.bits
        for rows, b in [(np.array([], int), a[:0]), ([4, 5], a)]:
            out = self.compare([2, 0], a, rows, b)
            self.assertFalse(out["exact"].size)
            np.testing.assert_array_equal(out["reference_only"], [0, 2])
            np.testing.assert_array_equal(out["current_only"], rows)

    def test_binding(self):
        a = self.bits
        for key in self.site:
            changed = dict(self.site)
            changed[key] = changed[key]+1 if key in ("step", "block") else "other"
            with self.assertRaises(ValueError):
                self.compare([0, 1], a, [0, 1], a, changed)
        for invalid in ({}, dict(self.site, block=True), dict(self.site, lineage=" ")):
            with self.assertRaises(ValueError):
                compare_rows([0, 1], a, [0, 1], a, grid_size=2,
                             reference_site=invalid, current_site=invalid)

    def test_bad_rows(self):
        a = self.bits
        for ids in ([1, 1], [-1, 0], [1, 10], [True, 2], [1., 2.],
                    np.array([0, 2**63], np.uint64), [1]):
            with self.assertRaises(ValueError):
                self.compare(ids, a, [0, 1], a)
        for b in (a.astype(np.float16), a[:, 0], np.tile(a, 2), a[:, :0]):
            with self.assertRaises(ValueError):
                self.compare([0, 1], a, [0, 1], b)
        for size in (0, True, 2**64):
            with self.assertRaises(ValueError):
                self.compare([0, 1], a, [0, 1], a, size=size)
