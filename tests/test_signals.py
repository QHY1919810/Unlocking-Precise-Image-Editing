import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.signals import curvature_spread, phase_loss, stroke_alignment


@unittest.skipIf(np is None, "Install NumPy for signal tests")
class SignalTests(unittest.TestCase):
    def test_full_spectrum(self):
        rng = np.random.default_rng(21)
        for w in (1, 8, 9):
            a, b = rng.normal(size=(2, 3, 3, w))
            shifts = [-2, 0, w+1]
            residual = b - np.stack([np.roll(a[:, i], s, -1)
                                     for i, s in enumerate(shifts)], axis=1)
            loss, grad = phase_loss(a, b, dx=shifts, modes=w//2+1)
            self.assertAlmostEqual(loss, np.mean(residual**2))
            np.testing.assert_allclose(grad, 2*residual/a.size, atol=1e-14)

    def test_fractional_phase_and_blind_spots(self):
        x = np.arange(12)[None, None, :]
        a = np.cos(x*np.pi/3)
        b = np.cos((x-.75)*np.pi/3)
        for d in (.75, 6.75):
            loss, grad = phase_loss(a, b+(-1.)**x, dx=d, modes=3)
            self.assertLess(loss, 1e-26)
            np.testing.assert_allclose(grad, 0, atol=1e-14)
        self.assertGreater(phase_loss(a, b, dx=-.75, modes=3)[0], .5)

    def test_gradient(self):
        a, b, v = np.random.default_rng(18).normal(size=(3, 2, 4, 9))
        args = dict(dx=[-1, 0, .125, .75], modes=3)
        step = 1e-5
        plus, minus = (phase_loss(a, b+s*v, **args)[0] for s in (step, -step))
        grad = phase_loss(a, b, **args)[1]
        self.assertAlmostEqual((plus-minus)/(2*step), np.sum(grad*v), places=9)

    def test_bad_phase(self):
        z = np.zeros((1, 3, 6))
        for d, k in (([1], 1), (np.nan, 1), (.2, 4), (2, 5), (1, 0), (1, True)):
            with self.assertRaises(ValueError):
                phase_loss(z, z, dx=d, modes=k)
        with self.assertRaises(ValueError):
            phase_loss(z, z[:, :1], dx=1, modes=2)

    def test_strokes(self):
        a = np.ones((2, 3, 5))
        a[:, 0, 0] = 0
        a[:, -1, -1] = .5
        b = .5+.5*a
        m = np.ones((3, 5))
        m[1, 1] = 0
        b[:, 1, 1] = 0
        args = dict(target=.5, block=2, floor=.02)
        np.testing.assert_allclose(stroke_alignment(a, b, m, **args), [1, .5, 1])
        b[:, -1, -1] = 1
        cosine, ratio, local = stroke_alignment(a, b, m, **args)
        self.assertAlmostEqual(cosine, 1/np.sqrt(1.25))
        self.assertAlmostEqual(ratio, .5/np.sqrt(1.25))
        self.assertAlmostEqual(local, (1+.02/np.sqrt(.29*.01))/2)

    def test_missing_or_shifted_ink(self):
        z = np.ones((1, 2, 4))
        a = z.copy()
        a[:, 0, 1] = 0
        m = z[0]
        args = dict(target=1, block=2, floor=.01)
        c, r, local = stroke_alignment(a, np.roll(a, 1, -1), m, **args)
        self.assertEqual((c, r), (0, 1))
        self.assertLess(local, .3)
        for b, mask in ((z, m), (a, 0*m), (a, -m), (a-1, m)):
            with self.assertRaises(ValueError):
                stroke_alignment(a, b, mask, **args)
        for k, v in (("target", 0), ("block", .5), ("block", 0), ("floor", np.inf)):
            with self.assertRaises(ValueError):
                stroke_alignment(a, a, m, **{**args, k: v})

    def test_masked_triplets(self):
        a = np.array([[1, 4, 5, 100, 0, 0, 4]])
        m = a != 100
        self.assertEqual(curvature_spread(a, m, axis=1), (3, 2))
        a[0, 3] = -500
        self.assertEqual(curvature_spread(a.T, m.T, axis=0), (3, 2))
        x = np.arange(7)[None]
        self.assertEqual(curvature_spread(x*x, m, axis=1), (0, 2))
        self.assertEqual(curvature_spread(x, m, axis=1), (0, 2))

    def test_unsupported(self):
        z = np.ones((2, 4))
        for mask, axis in ((z, 1), (z == 1, 0), (z == 1, 2), (z == 0, 1)):
            with self.assertRaises(ValueError):
                curvature_spread(z, mask, axis=axis)

