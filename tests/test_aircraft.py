"""Numerical and failure checks for aircraft-derived feature operations."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.aircraft import (
        airlight_delta, align_shifted, line_residual, project_ring,
    )


@unittest.skipIf(np is None, "requires NumPy")
class AircraftTests(unittest.TestCase):
    def test_three_references_and_protection(self):
        y, x = np.indices((2, 3))
        a = np.array([[[8, 2, 7], [10, 2, 99]]])
        args = (x == 0, x == 1, x == 2, x-1, np.ones_like(x))
        lock = (y == 1) & (x == 2)
        delta, tone, veil = airlight_delta(a, *args, contrast=.5, clearing=2, protected=lock)
        np.testing.assert_array_equal(tone, [7])
        np.testing.assert_array_equal(veil, [1.5])
        np.testing.assert_array_equal(delta, [[[-6.5, -3, .5], [-6.5, -3, 0]]])
        again = airlight_delta(a+20, *args, contrast=.5, clearing=2, protected=lock)
        np.testing.assert_array_equal(again[0], delta)

    def test_bad_light_inputs(self):
        a = np.ones((2, 3, 5))
        y, x = np.indices((3, 5))
        for side, lock in [(y, None), (y-1, x == 0)]:
            with self.assertRaises(ValueError):
                airlight_delta(a, x == 0, x == 1, x == 2, side, x/4,
                               contrast=1, clearing=1, protected=lock)

    def test_align_reflected_padding_and_fixed_sites(self):
        y, x = np.indices((4, 5))
        orig = (10*y+x)[None]
        reflected = np.pad(orig, ((0, 0), (1, 1), (1, 1)), mode="reflect")
        for dx, dy in [(1, -1), (-1, 1), (-1, -1), (1, 1), (0, 0)]:
            aux = reflected[:, 1-dy:5-dy, 1-dx:6-dx]
            out, ok = align_shifted(orig+8, aux, .25*np.ones_like(x),
                                    dx=dx, dy=dy, fixed=x == 2)
            expect = (x != 2) & (x+dx >= 0) & (x+dx < 5) & (y+dy >= 0) & (y+dy < 4)
            np.testing.assert_array_equal(ok, expect)
            np.testing.assert_array_equal(out, orig+8-2*expect)

    def test_alignment_empty_and_zero_weight(self):
        a = np.ones((3, 4, 5))
        for dx in (0, 5, -8):
            out, ok = align_shifted(a, a*3, a[0]*0, dx=dx, dy=0)
            np.testing.assert_array_equal(out, a)
            self.assertEqual(ok.sum(), 20 if dx == 0 else 0)
        with self.assertRaises(ValueError):
            align_shifted(a, a, a[0], dx=.5, dy=0)

    def test_line_matches_dense_solution(self):
        a = np.random.default_rng(3).normal(size=(3, 1, 7))
        m = np.array([[.5, 1, .3, 0, 1, .7, 1]])
        d = np.diff(np.eye(7), axis=0)
        lap = d.T@np.diag([.5, .3, 0, 0, .7, .7])@d
        ref = np.linalg.solve(lap+.25*np.eye(7), lap@a[:, 0].T).T
        got = line_residual(a, m, direction="horizontal", ridge=.25)
        np.testing.assert_allclose(got[:, 0], ref, atol=1e-13)
        other = line_residual(a.swapaxes(1, 2), m.T, direction="vertical", ridge=.25)
        np.testing.assert_allclose(other[:, :, 0], ref, atol=1e-13)

    def test_broken_chain_and_singletons(self):
        a = np.array([[[4, 4, 100, -3, -3, 0, 8]]])
        m = np.array([[1, 1, 0, 1, 1, 0, 1]])
        for direction in ("horizontal", "vertical"):
            got = line_residual(a, m, direction=direction, ridge=.1)
            np.testing.assert_array_equal(got, 0)
        b = a.copy()
        b[:, :, -4] = 3
        got = line_residual(b, m, direction="horizontal", ridge=.1)
        np.testing.assert_array_equal(got[:, :, :3], 0)
        self.assertGreater(got[0, 0, 3], 0)

    def test_invalid_line(self):
        a = np.ones((1, 2, 3))
        for direction, ridge in [("diagonal", .5), ("vertical", 0), ("horizontal", 1e-16)]:
            with self.assertRaises(ValueError):
                line_residual(a, a[0], direction=direction, ridge=ridge)

    def test_ring_and_inverse(self):
        angles = np.arange(0, 360, 15)
        r = np.array([[0], [.5], [1]])
        xy = project_ring(angles, r, [4, 3], [7, 2], depth=.25)
        self.assertEqual(xy.shape, (3, 24, 2))
        q = (xy-[4, 3])/[7, 2]
        uv = q/(1+.25*q[..., 1:])
        np.testing.assert_allclose(uv[..., 0], r*np.cos(np.deg2rad(angles)), atol=1e-13)
        np.testing.assert_allclose(uv[..., 1], r*np.sin(np.deg2rad(angles)), atol=1e-13)
        np.testing.assert_allclose(project_ring(0, 1, [3, 2], [4, 3], depth=0), [7, 2])

    def test_horizon_and_invalid_ring(self):
        for depth, radius in [(1, 1), (2, 1), (1-1e-10, 1), (0, -1)]:
            with self.assertRaises(ValueError):
                project_ring([0, 90], radius, [0, 0], [1, 1], depth=depth)

