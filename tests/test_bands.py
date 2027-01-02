"""Offline checks for region-aware feature contrast."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.bands import peer_contrast, stroke_correction


@unittest.skipIf(np is None, "Install NumPy for feature checks")
class BandTests(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(12).normal(size=(2, 9, 13))
        self.m = np.zeros((9, 13))
        self.m[2:7, :6] = 1
        self.m[2, :6] = .25
        self.args = dict(radius=2, floor=.001, limit=.12)
        self.gain = dict(gain_bounds=(.8, 1.2))

    def test_peer_votes_and_offset(self):
        x = np.array([[[1, -1, 2, -2, 4, -4, 4, -4]]])
        mask = np.arange(8)[None, :]
        peers = np.stack(((mask >= 2) & (mask < 4), mask >= 4)).astype(float)
        args = dict(radius=10, floor=1, max_boost=3, limit=4)
        delta, boost = peer_contrast(x, (mask < 2)*1., peers, **args)
        self.assertAlmostEqual(boost, np.sqrt(5)-1)
        np.testing.assert_allclose(delta, (mask < 2)*x*boost)
        shifted = x + 7*peers[0] - 5*peers[1]
        np.testing.assert_allclose(peer_contrast(shifted, (mask < 2)*1., peers, **args)[0], delta)

    def test_no_peer_texture_copy(self):
        x = self.a.copy()
        x[:, self.m > 0] = 0
        peers = (self.m == 0)[None].astype(float)
        d, boost = peer_contrast(x, self.m, peers, max_boost=.3, **self.args)
        self.assertEqual(boost, .3)
        self.assertFalse(d.any())
        d, boost = peer_contrast(self.a, self.m, self.m[None], max_boost=.3, **self.args)
        self.assertEqual(boost, 0)
        self.assertFalse(d.any())

    def test_bounds_and_outside(self):
        m = self.m
        a = self.a.copy()
        b = .1*a
        peers = (m == 0)[None].astype(float)
        x = np.where(m > 0, b, a)
        d, g = peer_contrast(x, m, peers, max_boost=2, **self.args)
        self.assertEqual(g, 2)
        s = stroke_correction(a, b, m, **self.gain, **self.args)
        for change in (s, d):
            self.assertTrue(change.any())
            self.assertTrue((abs(change) <= m*self.args["limit"]).all())
        a[:, m == 0] = 100
        b[:, m == 0] = -90
        actual = stroke_correction(a, b, m, **self.gain, **self.args)
        np.testing.assert_array_equal(s, actual)

    def test_stroke_offset_and_empty(self):
        for m in (self.m, self.m*0, np.eye(9, 13)):
            delta = stroke_correction(self.a, self.a+2, m, **self.gain, **self.args)
            np.testing.assert_allclose(delta, 0, atol=1e-12)
        d, g = peer_contrast(self.a, self.m*0, self.m[None], max_boost=1, **self.args)
        self.assertEqual(g, 0)
        self.assertFalse(d.any())

    def test_two_samples(self):
        a = np.array([[[-1., 1.]]])
        args = dict(radius=1, floor=1, limit=2, gain_bounds=(0, 2))
        d = stroke_correction(a, 0*a, np.ones((1, 2)), **args)
        np.testing.assert_allclose(d, a/np.sqrt(2))

    def test_recheck_alignment_and_noise(self):
        shifted = np.roll(self.a, 1, axis=2)
        d = stroke_correction(shifted, self.a, self.m, **self.gain, **self.args)
        self.assertTrue(d.any())
        noise = np.where(self.m > 0, self.a*.01, self.a)
        peers = (self.m == 0)[None].astype(float)
        delta, _ = peer_contrast(noise, self.m, peers, max_boost=.5, **self.args)
        self.assertGreater(np.linalg.norm((noise+delta)*self.m), np.linalg.norm(noise*self.m))

    def test_invalid(self):
        for key, bad in (("radius", True), ("radius", 1.5), ("limit", 0),
                         ("floor", -1), ("gain_bounds", (2, 3)), ("floor", np.inf)):
            args = {**self.args, **self.gain, key: bad}
            with self.assertRaises(ValueError):
                stroke_correction(self.a, self.a, self.m, **args)
        for peers in (self.m, self.m[None]*0, self.m[None]*2,
                      self.m[None, :-1], np.full((1, 9, 13), np.nan)):
            with self.assertRaises(ValueError):
                peer_contrast(self.a, self.m, peers, max_boost=1, **self.args)
        for m in (self.m*1e-15, self.m.T, -self.m):
            with self.assertRaises(ValueError):
                stroke_correction(self.a, self.a, m, **self.gain, **self.args)

