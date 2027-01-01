"""Small deterministic regressions for the optional NumPy feature operators."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.flight import (
        cockpit_grid, detail_correction, flyover_grid, lift_features, sample_visible,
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


if __name__ == "__main__":
    unittest.main()

