"""Offline regressions on synthetic RGB pairs for the optional inspection tool."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None
else:
    from docs.library.helpers.landmarks import inspect


@unittest.skipIf(np is None, "Install NumPy and Pillow for landmark checks")
class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((5, 7, 3), dtype=np.uint8)
        self.spec = {"size": [7, 5], "protected": {"patch": [1, 1, 7, 5]}}

    def patch(self, a, b):
        return inspect(a, b, self.spec)["protected"]["patch"]

    def test_peak_uses_global_xy_and_signed_difference(self):
        self.image[4, 6] = (255, 0, 0)
        other = np.zeros_like(self.image)
        p = self.patch(self.image, other)
        self.assertEqual(p["strongest_delta_at"], [6, 4])
        self.assertEqual(p["max_channel_change"], 255)
        self.assertAlmostEqual(p["mae"], 255 / (6 * 4 * 3))
        self.assertEqual(self.image[4, 6, 0], 255)
        self.assertFalse(other.any())

    def test_flat_and_unchanged(self):
        p = self.patch(self.image, self.image)
        self.assertIsNone(p["strongest_delta_at"])
        self.assertIsNone(p["detail_amplitude_ratio"])
        self.assertIsNone(p["signed_detail_alignment"])
        a = self.image.copy()
        a[2, 3] = 255
        self.assertEqual(self.patch(a, self.image)["detail_amplitude_ratio"], 0)
        json.dumps(p, allow_nan=False)

    def test_contrast_reversal_has_equal_energy(self):
        self.image[2, 4] = 255
        self.assertAlmostEqual(self.patch(self.image, self.image)["signed_detail_alignment"], 1)
        p = self.patch(self.image, 255 - self.image)
        self.assertAlmostEqual(p["detail_amplitude_ratio"], 1)
        self.assertAlmostEqual(p["signed_detail_alignment"], -1)

    def test_eye_and_isolated_point(self):
        self.image[0, :5] = np.array([10, 240, 40, 60, 200])[:, None]
        other = self.image.copy()
        other[0, 1] = 30
        spec = {"size": [7, 5], "points": {"mark": [1, 0]}, "eyes": {"eye": {
            "glint": [1, 0], "pupil": [0, 0], "iris": [[2, 0], [3, 0]], "sclera": [4, 0]}}}
        r = inspect(self.image, other, spec)
        self.assertEqual(r["points"]["mark"]["max_channel_change"], 210)
        self.assertAlmostEqual(r["eyes"]["eye"]["glint_pupil_gap_in"], 230)
        self.assertAlmostEqual(r["eyes"]["eye"]["glint_pupil_gap_out"], 20)
        self.assertAlmostEqual(r["eyes"]["eye"]["iris_pupil_gap_out"], 40)

    def test_invalid_input(self):
        for change in ({"size": [5, 7]}, {"points": {"a": [7, 4]}},
                       {"protected": {"a": [0, 0, 2, 4]}}, {"eyes": {"x": {}}},
                       {"points": {"a": [False, 1]}}, {"typo": {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inspect(self.image, self.image, {**self.spec, **change})
        for bad in (self.image[1:], self.image.astype(float), self.image.astype(int) - 1):
            with self.assertRaises(ValueError):
                inspect(self.image, bad, self.spec)

    def test_cli(self):
        script = Path(__file__).resolve().parents[1] / "docs/library/helpers/landmarks.py"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "image.png"
            Image.fromarray(self.image).save(src)
            config = Path(tmp) / "checks.json"
            config.write_text(json.dumps(self.spec), encoding="utf-8")
            raw = subprocess.check_output([sys.executable, "-B", script, src, src, config])
            self.assertEqual(json.loads(raw)["protected"]["patch"]["mae"], 0)


if __name__ == "__main__":
    unittest.main()

