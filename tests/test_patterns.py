import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.patterns import frequency_moments, ink_projection, point_contrast


@unittest.skipIf(np is None, "Requires NumPy")
class PatternTests(unittest.TestCase):
    def test_masked_impulse_and_origin(self):
        a = np.array([[[100., 1., 5.]]])
        freq = [[0, 0], [np.pi/2, 0], [-np.pi/2, 0]]
        m = frequency_moments(a, freq, origin=(1, 0), background=[1], weights=[[0, 1, 1]])
        np.testing.assert_allclose(m, [[2, 2j, -2j]], atol=1e-14)

    def test_reflection_and_chunk_boundary(self):
        a = np.arange(60).reshape(2, 5, 6)
        freq = np.linspace(-1.2, .9, 134).reshape(-1, 2)
        opts = dict(origin=[2.5, 2], background=[4, 9])
        reflected = frequency_moments(a[:, :, ::-1], freq, **opts)
        counterpart = frequency_moments(a, freq*[-1, 1], **opts)
        np.testing.assert_allclose(reflected, counterpart, atol=1e-13)

    def test_weakest_side_and_polarity(self):
        a = np.array([[0, 1, 0], [3, 5, 4], [0, 1, 0]])
        m, valid = point_contrast(a)
        self.assertEqual(valid.sum(), 1)
        self.assertEqual(m[1, 1], 1)
        np.testing.assert_array_equal(point_contrast(-a)[0], -m)
        a[1, 0] = 5
        self.assertFalse(point_contrast(a)[0].any())
        a[1, 0] = 7
        self.assertFalse(point_contrast(a)[0].any())

    def test_missing_neighbor(self):
        a = np.eye(5)
        lock = np.zeros_like(a, bool)
        lock[2, 1] = True
        m, valid = point_contrast(a, excluded=lock)
        self.assertFalse(valid[2, 2])
        self.assertFalse(m[~valid].any())
        self.assertFalse(point_contrast(a[:2])[1].any())

    def test_projection_clamps_and_removes_offset(self):
        a = np.array([[[1, 0, 0]], [[2, 2, 2]]])
        r = np.array([[[-5, 5, 1000]], [[1, 8, 10]]])
        masks = [[1, 0, 0]], [[0, 1, 0]], [[1, 1, 0]]
        opts = dict(ridge=3, limit=.25)
        update, direction = ink_projection(a, r, *masks, **opts)
        np.testing.assert_allclose(direction, [.5, 0])
        np.testing.assert_allclose(update, [[[-.125, .125, 0]], [[0, 0, 0]]])
        other = ink_projection(a, r+17, *masks, **opts)[0]
        np.testing.assert_allclose(update, other)
        self.assertFalse(ink_projection(a*0, r, *masks, **opts)[0].any())

    def test_invalid_fields(self):
        a = np.ones((1, 2, 3))
        m = a[0]
        with self.assertRaises(ValueError):
            ink_projection(a, a, m, m, m, ridge=1, limit=2)
        for f, w in [([[0, 0]], m*0), ([1, 2], m), ([[np.nan, 0]], m)]:
            with self.assertRaises(ValueError):
                frequency_moments(a, f, origin=(0, 0), background=[0], weights=w)
        with self.assertRaises(ValueError):
            point_contrast(a)
