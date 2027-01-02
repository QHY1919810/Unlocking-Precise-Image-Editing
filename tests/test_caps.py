import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from docs.library.operators.caps import cap_sections, edge_offsets


@unittest.skipIf(np is None, "Requires NumPy")
class CapTests(unittest.TestCase):
    def test_complete_sphere(self):
        top, bottom, rim, volume = cap_sections([-3, 0, 3, 6], radius=5, vertical=5,
                                                height=10, elevation=30)
        np.testing.assert_allclose(top[:3], -5*np.cos(np.pi/6)-np.array([4, 5, 4]))
        np.testing.assert_allclose(bottom[:3]-top[:3], [8, 10, 8])
        self.assertTrue(np.isnan(top[-1]) and np.isnan(bottom[-1]))
        self.assertEqual(rim[1], 0)
        self.assertTrue(np.isnan(rim[0]))
        self.assertAlmostEqual(volume, 4*np.pi*125/3)

    def test_shallow_side_view(self):
        top, bottom, rim, volume = cap_sections([0, 3, 4], radius=4, vertical=2,
                                                height=1, elevation=0)
        np.testing.assert_allclose(top[:2], [-1, 1-np.sqrt(7)/2])
        np.testing.assert_array_equal(bottom[:2], [0, 0])
        self.assertTrue(np.isnan(top[2]) and np.isnan(rim[2]))
        self.assertAlmostEqual(volume, 20*np.pi/3)

    def test_overhead_and_hidden_contact(self):
        top, bottom, rim, _ = cap_sections([0, 2.99], radius=3, vertical=4,
                                           height=6, elevation=90)
        self.assertAlmostEqual(top[0], -3)
        self.assertAlmostEqual(bottom[0], 3)
        self.assertAlmostEqual(rim[0], 3*np.sqrt(.75))
        self.assertTrue(np.isfinite(bottom[1]) and np.isnan(rim[1]))

    def test_first_vs_strongest(self):
        a = np.zeros((12, 2))
        a[3:, 0] = 2
        a[8:, 0] = 9
        opts = dict(radius=6, minimum=1, relative=.25)
        delta, strength, ok = edge_offsets(a, [0, 1], [5.5, 4], pick="first", **opts)
        self.assertEqual(delta[0], -3.5)
        self.assertEqual(strength[0], 2)
        self.assertTrue(np.isnan(delta[1]) and not ok[1])
        delta, strength, _ = edge_offsets(a, [0], [5.5], **opts)
        self.assertEqual(delta[0], 1.5)
        self.assertEqual(strength[0], 7)

    def test_no_wrap_or_excluded_contrast(self):
        a = np.zeros((8, 1))
        a[-1] = 9
        self.assertFalse(edge_offsets(a, [0], [0], radius=2, minimum=1)[2].any())
        for row in (5, 6, 7):
            lock = np.zeros_like(a, bool)
            lock[row] = True
            evidence = edge_offsets(a, [0], [6], radius=10, minimum=1, excluded=lock)
            self.assertFalse(evidence[2].any())
        self.assertFalse(edge_offsets(a[:1], [0], [0], radius=1, minimum=1)[2].any())

    def test_bad_inputs(self):
        for h, angle in [(0, 1), (3, 0), (1, -1), (1, 91)]:
            with self.assertRaises(ValueError):
                cap_sections([0], radius=1, vertical=1, height=h, elevation=angle)
        for x, r, t in [([2], 2, [0]), ([0], True, [0]), ([0], 0, [np.nan]),
                        ([0], 1, [-1]), ([0, 1], 1, [0])]:
            with self.assertRaises(ValueError):
                edge_offsets(np.eye(2), x, t, radius=r, minimum=1)
