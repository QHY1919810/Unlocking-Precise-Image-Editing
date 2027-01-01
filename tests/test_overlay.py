"""Tests for feature transport under fixed markings."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.overlay import fit_transition, move_behind_marks


@unittest.skipIf(np is None, "Install NumPy for feature transport checks")
class OverlayTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((5, 9))
        self.grid = np.stack((x, y), axis=-1).astype(float)
        self.t = (x + y) / 12
        self.base = np.stack((2*self.t-3, 4-self.t))
        self.alpha = np.zeros_like(self.t)
        self.alpha[:, 3] = 1
        self.alpha[:, 4] = .25
        self.source = (1-self.alpha)*self.base + self.alpha*7
        self.region = np.ones_like(self.t)

    def move(self, grid, **kw):
        return move_behind_marks(self.source, grid, self.base, self.alpha,
                                 region=self.region, **kw)

    def test_hidden_transition_from_mixed_references(self):
        weights = (self.alpha == 0) * (.2 + .6*self.t)
        estimate = fit_transition(self.source, self.t, weights, min_spread=.1)
        np.testing.assert_allclose(estimate, self.base, atol=1e-13)
        damaged = self.source.copy()
        damaged[:, self.alpha > 0] = -100
        replay = fit_transition(damaged, self.t, weights, min_spread=.1)
        np.testing.assert_array_equal(estimate, replay)

    def test_binary_transition_equals_two_weighted_means(self):
        a = np.array([[[1., 4., 5., 8.]]])
        t = [[0, 0, 1, 1]]
        out = fit_transition(a, t, [[1, .5, .5, 1]], min_spread=.2)
        np.testing.assert_allclose(out, [[[2, 2, 7, 7]]])

    def test_fractional_shift_without_duplicate_mark(self):
        original = self.source.copy()
        out, valid = self.move(self.grid - [1.5, 0])
        shifted = (self.base[:, :, 1:-1] + self.base[:, :, :-2]) / 2
        alpha = self.alpha[:, 2:]
        expected = shifted*(1-alpha) + 7*alpha
        np.testing.assert_allclose(out[:, :, 2:], expected, atol=1e-13)
        np.testing.assert_array_equal(out[:, ~valid], original[:, ~valid])
        self.assertFalse(valid[:, :2].any())
        self.assertFalse(valid[:, 3].any())
        self.assertTrue(valid[:, 4:].all())
        np.testing.assert_array_equal(original, self.source)

    def test_unknown_source_and_native_partial_coverage(self):
        known = np.ones_like(self.t, dtype=bool)
        known[:, 4] = False
        out, valid = self.move(self.grid - [1.5, 0], known=known)
        # x=4 needs its own background. x=5,6 both sample x=4.
        self.assertFalse(valid[:, 4:7].any())
        self.assertTrue(valid[:, 7:].all())
        np.testing.assert_array_equal(out[:, ~valid], self.source[:, ~valid])
        # A zero-weight neighbor does not invalidate an integer sample.
        _, valid = self.move(self.grid - [2, 0], known=known)
        self.assertTrue(valid[:, 5].all())

    def test_protection_identity_and_blend(self):
        identity, _ = self.move(self.grid)
        np.testing.assert_array_equal(identity, self.source)
        shifted = self.grid + [0, 1]
        full, _ = self.move(shifted)
        self.region[:] = .4
        self.region[0] = 0
        front = self.t < .7
        partial, valid = self.move(shifted, front=front)
        np.testing.assert_allclose(partial[:, valid],
                                   (.6*self.source+.4*full)[:, valid])
        self.assertFalse(valid[0].any())
        self.assertFalse(valid[~front].any())
        np.testing.assert_array_equal(partial[:, ~valid], self.source[:, ~valid])

    def test_well_spread_references_can_still_miss_texture(self):
        # A patterned field violates the assumption of two uniform materials.
        x = self.grid[..., 0]
        patterned = self.base + (x % 2)
        visible = self.alpha == 0
        fitted = fit_transition(patterned, self.t, visible, min_spread=.1)
        self.assertGreater(float(np.max(np.abs((fitted-patterned)[:, visible]))), .3)
        # Withhold the unreliable field and keep unsupported sites unchanged.
        result, valid = move_behind_marks(self.source, self.grid - [2, 0],
                                          fitted, self.alpha, region=self.region,
                                          known=visible)
        self.assertFalse(valid[:, 5:7].any())
        np.testing.assert_array_equal(result[:, ~valid], self.source[:, ~valid])

    def test_invalid_fields_and_uncertain_fit(self):
        for weights in [self.region*0, self.region*2, self.region*np.nan, self.t[1:]]:
            with self.assertRaises(ValueError):
                fit_transition(self.source, self.t, weights, min_spread=.1)
        for fraction in [self.t*0, .5 + .01*self.t]:
            with self.assertRaises(ValueError):
                fit_transition(self.source, fraction, self.region, min_spread=.1)
        with self.assertRaises(ValueError):
            self.move(self.grid, known=self.t)
        with self.assertRaises(ValueError):
            self.move(self.grid[:, :-1])
        with self.assertRaises(ValueError):
            move_behind_marks(self.source, self.grid, self.base[:1], self.alpha,
                              region=self.region)


if __name__ == "__main__":
    unittest.main()
