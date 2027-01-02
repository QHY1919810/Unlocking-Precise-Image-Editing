import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.highlights import channel_deficit_loss, highlight_target


@unittest.skipIf(np is None, "Requires NumPy")
class HighlightTests(unittest.TestCase):
    def test_tie_hinge_and_exclusion(self):
        a = np.array([[[.75, .5, 1]], [[.25, .25, 0]], [[.75, .75, 1]]])
        cost, grad, gap = channel_deficit_loss(a, [[1, .5, 0]], channel=1,
                                                margin=.25, quadratic=2)
        self.assertAlmostEqual(cost, .25)
        np.testing.assert_allclose(gap, [[.5, .25, 0]])
        np.testing.assert_allclose(grad[:, 0, 0], [2/3, -4/3, 2/3])
        self.assertFalse(grad[:, :, 1:].any())

    def test_derivative_and_permutation(self):
        a = np.array([[[.1, .2]], [[.6, .1]], [[.8, .6]]])
        def loss(rgb, channel=0):
            return channel_deficit_loss(rgb, [[.2, .8]], channel=channel,
                                         margin=.1, quadratic=.7)
        cost, grad, gap = loss(a)
        self.assertLess(gap[0, 1], 0)
        self.assertEqual(cost, loss(a[::-1], 2)[0])
        np.testing.assert_allclose(grad, loss(a[::-1], 2)[1][::-1])
        for index in np.ndindex(a.shape):
            shift = np.zeros_like(a)
            shift[index] = 1e-6
            numeric = (loss(a + shift)[0] - loss(a - shift)[0]) / 2e-6
            self.assertAlmostEqual(numeric, grad[index])

    def test_targets(self):
        a = np.array([[[1., .5, 0]], [[.5, .5, 0]], [[0, .5, 0]]])
        out, drop = highlight_target(a, [[1, .5, 1]], floor=.25,
                                     strength=1, protected=[[0, .5, 0]])
        np.testing.assert_allclose(drop, [[.25, .0625, 0]])
        np.testing.assert_allclose(out[:, 0, 0], [.5, .25, 0])
        np.testing.assert_allclose(out.mean(0), a.mean(0) - drop)
        fixed, _ = highlight_target(a, [[1, 0, 1]], floor=0, strength=1,
                                    protected=[[1, 0, 0]])
        np.testing.assert_array_equal(fixed, a)

    def test_no_false_positive_on_single_high_channel(self):
        a = np.array([[[1]], [[.1]], [[.1]]])
        cost, grad, _ = channel_deficit_loss(a, [[1]], channel=1, margin=0, quadratic=1)
        self.assertEqual(cost, 0)
        self.assertFalse(grad.any())
        out, _ = highlight_target(a, [[1]], floor=.5, strength=1)
        np.testing.assert_array_equal(out, a)

    def test_invalid(self):
        a = np.ones((3, 1, 1))
        for channel in (True, -1, 3, .5):
            with self.assertRaises(ValueError):
                channel_deficit_loss(a, [[1]], channel=channel, margin=.1, quadratic=1)
        with self.assertRaises(ValueError):
            channel_deficit_loss(a, [[0]], channel=0, margin=.1, quadratic=1)
        for bad in (a[:2], a*2, a*np.nan):
            with self.assertRaises(ValueError):
                highlight_target(bad, [[1]], floor=.1, strength=1)
        with self.assertRaises(ValueError):
            highlight_target(a, [[1]], floor=.1, strength=1.1)
