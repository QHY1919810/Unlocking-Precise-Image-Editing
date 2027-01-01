"""Small deterministic regressions for the optional NumPy feature operators."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.flight import (
        _adjoint, _fit_lift, _lift, cockpit_grid, detail_correction, flyover_grid,
        lift_features, refine_lift, sample_visible,
    )


@unittest.skipIf(np is None, "Install NumPy for feature operator checks")
class FlightTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(35, dtype=float).reshape(1, 5, 7)
        self.xy = np.indices((5, 7))[::-1].transpose(1, 2, 0).astype(float)

    def test_identity_and_y_down_rotation(self):
        grid, front = cockpit_grid((5, 7), (3, 2), 5, 0, 0)
        out, valid = sample_visible(self.x, grid, front=front)
        np.testing.assert_array_equal(self.x, out)
        self.assertTrue(valid.all())
        rolled, _ = cockpit_grid((5, 7), (3, 2), 5, 90, 0)
        np.testing.assert_allclose(rolled[2, 4], [3, 3])
        pitched, _ = cockpit_grid((5, 7), (3, 2), 5, 0, 45)
        np.testing.assert_allclose(pitched[2, 3], [3, -3])

    def test_behind_camera(self):
        grid, front = cockpit_grid((5, 7), (3, 2), 1, 0, 90)
        self.assertFalse(front[:3].any())
        self.assertTrue(np.isfinite(grid).all())
        out, valid = sample_visible(self.x, grid, front=front)
        self.assertFalse(valid[:3].any())
        np.testing.assert_array_equal(out[:, :3], self.x[:, :3])

    def test_separate_depths_and_ground_transition(self):
        grid, depth = flyover_grid((5, 7), (3, 2), 0, 1, .5, 4, 6, (1, 3))
        self.assertEqual(depth[0, 3], 0)
        self.assertEqual(depth[0, 0], 6)
        self.assertEqual(depth[2, 0], 3.5)
        np.testing.assert_array_equal(depth[4], np.full(7, 3))
        np.testing.assert_allclose(grid[4, 0], [1.8, 2.2])
        identity, _ = flyover_grid((5, 7), (3, 2), 0, 1, 0, 4, 6, (1, 3))
        np.testing.assert_array_equal(identity, self.xy)

    def test_exclude_hidden_taps_without_leaking(self):
        grid = self.xy.copy()
        grid[..., 0] += .5
        hidden = np.zeros((5, 7), dtype=bool)
        hidden[:, 2] = True
        fixed = np.zeros_like(hidden)
        fixed[1] = True
        out, valid = sample_visible(self.x, grid, fixed=fixed, occluded=hidden)
        self.assertEqual(out[0, 0, 1], 1)
        self.assertEqual(out[0, 0, 2], 3)
        self.assertEqual(out[0, 0, 3], 3.5)
        np.testing.assert_array_equal(out[:, 1], self.x[:, 1])
        self.assertFalse(valid[1].any() or valid[:, -1].any())
        out, valid = sample_visible(self.x, grid, occluded=~np.zeros_like(hidden))
        self.assertFalse(valid.any())
        np.testing.assert_array_equal(out, self.x)

    def test_scene_fit_generalizes_to_new_patches(self):
        rng = np.random.default_rng(45)
        low = rng.normal(size=(2, 12, 13))
        query = rng.normal(size=(2, 6, 5))

        def reference(a):
            high = (2*a[::-1]+.7).repeat(2, 1).repeat(2, 2)
            high[:, 1::2, ::2] += .5
            return high

        out = lift_features(low, reference(low), query, 1e-8)
        np.testing.assert_allclose(out, reference(query), atol=1e-6)
        with self.assertRaises(ValueError):
            lift_features(low*0, reference(low), query, .1)

    def test_detail_clipping_and_offset(self):
        zone = np.ones((5, 7))
        zone[:, 0] = 0
        opts = dict(radius=2, floor=.1, gain_bounds=(.7, 1.3), limit=.5)
        ref = self.x.copy()
        ref[:, 2, 4] += 20
        np.testing.assert_allclose(detail_correction(ref, ref+6, zone, **opts), 0, atol=1e-11)
        corr = detail_correction(ref, self.x, zone, **opts)
        self.assertEqual(corr[0, 2, 4], .5)
        self.assertTrue((np.abs(corr) <= .5).all())
        self.assertFalse(corr[:, :, 0].any())
        self.assertEqual(ref[0, 2, 4], 38)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            cockpit_grid((5, 7), (3, 2), 0, 5, 2)
        with self.assertRaises(ValueError):
            flyover_grid((5, 7), (3, 2), 0, 1, .1, 1, 2, (1, 1))
        with self.assertRaises(ValueError):
            sample_visible(self.x, self.xy, fixed=self.x[0])
        with self.assertRaises(ValueError):
            sample_visible(self.x, self.xy*np.nan)
        with self.assertRaises(ValueError):
            lift_features(self.x, self.x, self.x, .05)
        with self.assertRaises(ValueError):
            detail_correction(self.x, self.x, self.x[0], radius=2,
                              floor=.01, gain_bounds=(.5, 1.5), limit=1)


@unittest.skipIf(np is None, "Install NumPy for feature operator checks")
class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(41)
        self.low = self.rng.normal(size=(2, 7, 10))
        self.high = self.rng.normal(size=(2, 14, 20)) + 2
        self.q = self.rng.normal(size=(2, 2, 3))
        self.region = np.array([[0, 1, .5], [.2, .9, 0]])
        self.options = dict(ridge=.1, damping=.4, iterations=30, limit=100)

    def run_fit(self, target, **kw):
        return refine_lift(self.low, self.high, self.q, target, self.region,
                           **{**self.options, **kw})

    def test_adjoint_including_degenerate_borders(self):
        fit = _fit_lift(self.low, self.high, .1)
        for shape in [(2, 1, 1), (2, 1, 5), (2, 4, 1), (2, 3, 5)]:
            q = self.rng.normal(size=shape)
            y = _lift(q, fit) - _lift(np.zeros_like(q), fit)
            v = self.rng.normal(size=y.shape)
            self.assertAlmostEqual(float(np.sum(v*y)), float(np.sum(q*_adjoint(v, fit[0]))))

    def test_against_dense_regularized_solution(self):
        for levels in (1, 2):
            def project(x):
                for _ in range(levels):
                    x = lift_features(self.low, self.high, x, .1)
                return x

            baseline = project(self.q)
            target = self.rng.normal(size=baseline.shape)
            rhs = (target-baseline).ravel()
            columns = []
            for v in np.eye(self.q.size):
                query = self.q + self.region*v.reshape(self.q.shape)
                columns.append((project(query)-baseline).ravel())
            a = np.stack(columns, axis=1)
            ref = np.linalg.solve(a.T @ a + .4*np.eye(self.q.size), a.T @ rhs)
            result, (before, after) = self.run_fit(target)
            np.testing.assert_allclose(result, self.q+self.region*ref.reshape(self.q.shape),
                                       rtol=1e-9, atol=1e-10)
            self.assertAlmostEqual(before, float(rhs @ rhs))
            self.assertAlmostEqual(after, float(np.sum((target-project(result))**2)))
            self.assertLess(after, before)

    def test_lock_cap_and_zero_residual(self):
        old = self.q.copy()
        target = lift_features(self.low, self.high, self.q, .1)
        result, errors = self.run_fit(target)
        np.testing.assert_array_equal(result, old)
        self.assertEqual(errors, (0, 0))
        result, (a, b) = self.run_fit(target+10, limit=.01)
        self.assertLess(b, a)
        self.assertTrue((np.abs(result-old) <= self.region*.01+1e-14).all())
        np.testing.assert_array_equal(result[:, self.region == 0], old[:, self.region == 0])
        self.region[:] = 0
        result, (a, b) = self.run_fit(target+10)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(result, old)
        np.testing.assert_array_equal(self.q, old)

    def test_locked_coarse_cell_does_not_lock_neighboring_fine_blocks(self):
        self.q = np.zeros((2, 5, 5))
        self.region = np.zeros((5, 5))
        self.region[2, 2] = 1
        baseline = lift_features(self.low, self.high, self.q, .1)
        target = lift_features(self.low, self.high, self.q+self.region, .1)
        result, _ = self.run_fit(target)
        fine = lift_features(self.low, self.high, result, .1)
        self.assertEqual(float(result[0, 2, 1]), 0)
        self.assertTrue(np.any(fine[:, 4:6, 2:4] != baseline[:, 4:6, 2:4]))
        np.testing.assert_array_equal(fine[:, :, :2], baseline[:, :, :2])

    def test_invalid_solver_inputs(self):
        target = np.zeros((2, 4, 6))
        for kw in [dict(damping=0), dict(iterations=True), dict(iterations=-1),
                   dict(limit=np.inf), dict(limit=-1), dict(ridge=0)]:
            with self.assertRaises(ValueError):
                self.run_fit(target, **kw)
        for bad in [target[:, :, :-1], target[:1], target+np.nan]:
            with self.assertRaises(ValueError):
                self.run_fit(bad)
        self.region[0, 0] = 1.01
        with self.assertRaises(ValueError):
            self.run_fit(target)


if __name__ == "__main__":
    unittest.main()

