"""Deterministic checks for alignment, material statistics and contact tone."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.appearance import align_detail, contact_tone, match_material


@unittest.skipIf(np is None, "Install NumPy for feature checks")
class AppearanceTests(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(14).normal(size=(4, 11, 16))
        self.m = np.ones((11, 16))
        self.align = dict(search=2, sharpness=25, penalty=.2, floor=1e-6)
        self.transfer = dict(strength=.4, mean_gain=.6, spread_bounds=(.75, 1.3), floor=1e-5)
        self.contact = dict(offset=(1, 0), radius=1, floor=.01, contrast=2., strength=.4)

    def test_recover_shift_without_edge_wrap(self):
        b = np.zeros_like(self.a)
        b[:, :, 1:] = self.a[:, :, :-1]
        original = b.copy()
        out, peak = align_detail(self.a, b, self.m, **self.align)
        interior = np.s_[:, 3:-3, 3:-4]
        np.testing.assert_allclose(out[interior], self.a[interior], atol=.002)
        self.assertTrue(((0 <= peak) & (peak <= 1)).all())
        np.testing.assert_array_equal(original, b)
        b[:, :, -1] = 1000
        other, _ = align_detail(self.a, b, self.m, **self.align)
        np.testing.assert_allclose(out[:, :, 0], other[:, :, 0], atol=1e-12)

    def test_protected_inputs_and_outputs(self):
        b = self.a[:, ::-1].copy()
        self.m[:, 7:9] = 0
        result, score = align_detail(self.a, b, self.m, **self.align)
        b[:, :, 7:9] = 1e6
        other, _ = align_detail(self.a, b, self.m, **self.align)
        np.testing.assert_array_equal(result[:, self.m > 0], other[:, self.m > 0])
        np.testing.assert_array_equal(other[:, self.m == 0], b[:, self.m == 0])
        self.assertFalse(score[:, 7:9].any())

    def test_no_texture_and_identity(self):
        b = np.ones_like(self.a)
        out, score = align_detail(self.a, b, self.m, **self.align)
        np.testing.assert_array_equal(out, b)
        self.assertFalse(score.any())
        same, _ = align_detail(self.a, self.a, self.m, **self.align)
        np.testing.assert_array_equal(same, self.a)

    def test_peak_is_not_a_correctness_score(self):
        # Only one candidate is available, even though its sign is wrong.
        b = -self.a
        out, peak = align_detail(self.a, b, self.m, **dict(self.align, search=0))
        np.testing.assert_array_equal(out, b)
        np.testing.assert_array_equal(peak, self.m)
        self.assertGreater(float(np.max(abs(out-self.a))), 1)

    def test_preserve_norm_and_donor(self):
        x = np.indices(self.m.shape)[1]
        old = self.a.copy()
        out = match_material(self.a, x < 5, x >= 8, **self.transfer)
        np.testing.assert_array_equal(old, self.a)
        np.testing.assert_array_equal(out[:, x < 8], old[:, x < 8])
        np.testing.assert_allclose(np.linalg.norm(out, axis=0), np.linalg.norm(old, axis=0))
        self.assertGreater(float(np.max(abs(out-old))), .01)

    def test_zero_vector_and_cancellation(self):
        a = np.array([[[1., -1., 0.]], [[0., 0., 0.]]])
        opts = dict(strength=.5, mean_gain=1., spread_bounds=(1., 1.), floor=1e-5)
        for target in [[[0, 1, 0]], [[0, 0, 1]]]:
            out = match_material(a, [[1, 0, 0]], target, **opts)
            np.testing.assert_array_equal(out, a)

    def test_contact_direction_gate_and_protection(self):
        a = np.zeros((2, 9, 13))
        a[:, :, :4] = 5.
        x = np.indices(a.shape[1:])[1]
        opts = dict(self.contact, offset=(2, 0), radius=0)
        delta, gate = contact_tone(a, a+2., x >= 9, x != 6, **opts)
        self.assertGreater(gate[4, 5], .9)
        self.assertFalse(gate[:, :2].any())
        self.assertFalse(delta[:, :, 6].any())
        np.testing.assert_allclose(delta[0], -.8*gate)
        same, _ = contact_tone(a, a, x >= 9, x != 6, **opts)
        self.assertFalse(same.any())

    def test_invalid_inputs(self):
        for radius in [-1, True, .5]:
            with self.assertRaises(ValueError):
                align_detail(self.a, self.a, self.m, **dict(self.align, search=radius))
        with self.assertRaises(ValueError):
            align_detail(self.a, self.a, self.m*2, **self.align)
        with self.assertRaises(ValueError):
            match_material(self.a, self.m, self.m, **self.transfer)
        with self.assertRaises(ValueError):
            match_material(self.a, self.m, self.m*0, **self.transfer)
        for bad in [self.m, self.m < 0, np.ones((1, 1), bool)]:
            with self.assertRaises(ValueError):
                contact_tone(self.a, self.a, bad, self.m, **self.contact)


if __name__ == "__main__":
    unittest.main()
