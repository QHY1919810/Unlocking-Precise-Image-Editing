"""Behavior of local contrast, structure sampling and weighted fine detail."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.structure import detail_loss, sample_structure, surface_contrast


@unittest.skipIf(np is None, "Install NumPy for structure tests")
class StructureTests(unittest.TestCase):
    def test_contrast_direction_and_norm(self):
        a = np.zeros((2, 3, 3))
        a[1] = 1
        a[:, 1, 1] = [1, 0]
        out, used = surface_contrast(a, np.ones((3, 3)), strength=.5)
        self.assertEqual(used.sum(), 1)
        np.testing.assert_allclose(out[:, 1, 1], [3/np.sqrt(10), -1/np.sqrt(10)])
        np.testing.assert_array_equal(out[:, ~used], a[:, ~used])
        np.testing.assert_array_equal(a[:, 1, 1], [1, 0])

    def test_border_and_cancellation(self):
        a = np.full((1, 3, 4), 2.)
        a[0, 1, 1] = 1
        m = np.zeros((3, 4))
        m[1, 1] = 1
        for b in (a, 0*a, a[:, :2]):
            out, used = surface_contrast(b, m[:b.shape[1]], strength=1)
            self.assertFalse(used.any())
            np.testing.assert_array_equal(out, b)

    def test_protected_reads(self):
        a = np.random.default_rng(8).normal(size=(3, 6, 5))
        m = np.ones((6, 5))
        locked = np.eye(6, 5, dtype=bool)
        out, used = surface_contrast(a, m, strength=.35, protected=locked)
        b = a.copy()
        b[:, locked] = 20
        other, _ = surface_contrast(b, m, strength=.35, protected=locked)
        self.assertTrue(used.any())
        self.assertFalse(used[locked].any())
        np.testing.assert_array_equal(out[:, ~locked], other[:, ~locked])
        np.testing.assert_allclose(np.linalg.norm(out, axis=0), np.linalg.norm(a, axis=0))

    def test_three_taps_and_clamp(self):
        a = np.array([[[0., 1., 4., 9., 16.]]])
        grid = np.indices((1, 5))[::-1].transpose(1, 2, 0)
        out, ok = sample_structure(a, grid, [1, 0], [4.7],
                                   side_weight=.25, pull=.5, limit=1.)
        np.testing.assert_array_equal(ok, [[False, True, True, True, False]])
        np.testing.assert_allclose(out, [[[0, 2, 4.6, 9, 16]]])

    def test_missing_side_and_fixed(self):
        a = np.arange(5)[None, None, :]
        grid = np.indices((1, 5))[::-1].transpose(1, 2, 0)
        out, ok = sample_structure(a, grid, [1, 0], [7], fixed=a[0] == 3,
                                   occluded=a[0] == 1, side_weight=.2, pull=1, limit=5)
        self.assertFalse(ok.any())
        np.testing.assert_array_equal(out, a)

    def test_detail_constant_and_isolated(self):
        a = np.zeros((1, 1, 4))
        b = np.array([[[1, 1, 7, -2.]]])
        cost, grad = detail_loss(a, b, [[1, .5, 0, .5]], strength=10)
        self.assertEqual(cost, 1.75)
        np.testing.assert_allclose(grad, [[[1, .5, 0, -1]]])

    def test_detail_adjoint_at_borders_and_holes(self):
        a, b, v = np.random.default_rng(21).normal(size=(3, 2, 3, 4))
        m = np.array([[.3, 0, .4, 1], [0, .2, .9, .2], [.1, .7, 0, .4]])
        cost, grad = detail_loss(a, b, m, strength=1.5)
        b[:, m == 0] += 100
        self.assertEqual(cost, detail_loss(a, b, m, strength=1.5)[0])
        np.testing.assert_array_equal(grad[:, m == 0], 0)
        eps = 1e-5
        plus, minus = (detail_loss(a, b+r*v, m, strength=1.5)[0] for r in (eps, -eps))
        self.assertAlmostEqual((plus-minus)/(2*eps), np.sum(grad*v), places=8)

    def test_bad_inputs(self):
        a = np.ones((1, 3, 4))
        m = a[0]
        grid = np.zeros((3, 4, 2))
        for w, s in ((0, 1), (.5, .4), (.1, 1.2), (.1, -1)):
            with self.assertRaises(ValueError):
                sample_structure(a, grid, [1, 0], [1], side_weight=w, pull=s, limit=1)
        for mask in (0*m, -m, m.T):
            with self.assertRaises(ValueError):
                detail_loss(a, a, mask, strength=1)
        with self.assertRaises(ValueError):
            surface_contrast(a, m, strength=-1)
        with self.assertRaises(ValueError):
            surface_contrast(a, m, strength=1, protected=m)

