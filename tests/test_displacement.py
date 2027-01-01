"""Analytic checks of per-point motion and independent stationary drift."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from docs.library.helpers.displacement import displacement_errors, report


class DisplacementTests(unittest.TestCase):
    def setUp(self):
        self.start = {"cap": (2, 7), "tip": (5, 4), "pin": (1, 3)}
        self.end = {"pin": (1, 4), "tip": (5, 4), "cap": (2, 4.5)}

    def test_missed_part_and_anchor_drift(self):
        result = report(self.start, self.end, (0, -2.5), ["pin"])
        self.assertEqual(result["points"]["cap"]["error_xy"], (0, 0))
        self.assertEqual(result["moving"]["worst_points"], ["tip"])
        self.assertEqual(result["moving"]["max_error"], 2.5)
        self.assertEqual(result["stationary"]["max_error"], 1)
        self.assertEqual(result["points"]["pin"]["expected_xy"], (0, 0))
        self.assertEqual(self.end["cap"], (2, 4.5))

    def test_opposite_errors_do_not_cancel(self):
        data = report({"a": [0, 0], "b": [0, 1]}, {"a": [4, 4], "b": [-2, -3]}, [1, 0])
        self.assertEqual(data["moving"], {"count": 2, "max_error": 5, "worst_points": ["a", "b"]})
        self.assertIsNone(data["stationary"])

    def test_mixed_vectors(self):
        v = {"cap": (0, -2.25), "tip": (-1, 0)}
        self.assertEqual(displacement_errors(self.start, self.end, v, {"pin"}),
                         {"cap": (0, -.25), "tip": (1, 0), "pin": (0, 1)})
        data = report(self.start, self.start, {}, list(self.start))
        self.assertEqual(data["stationary"]["worst_points"], [])
        self.assertIsNone(data["moving"])

    def test_invalid(self):
        for req, fixed in (({"cap": (0, 1)}, []), (dict(self.start), ["pin"]),
                           ((1, 2), "pin"), ((0, 1), ["pin", "pin"]), ((1, 1), ["oops"]),
                           ([False, 0], []), ([0, float("nan")], []), ([0], []), ("xy", [])):
            with self.subTest(req=req, fixed=fixed), self.assertRaises(ValueError):
                report(self.start, self.end, req, fixed)
        for end in ({}, {"tip": (0, 0)}, {**self.end, "cap": [1, float("inf")]}):
            with self.assertRaises(ValueError):
                displacement_errors(self.start, end, (0, 0))
        with self.assertRaises(ValueError):
            report({"a": [-1e308, 0]}, {"a": [1e308, 0]}, [0, 0])

    def test_cli_and_duplicate_keys(self):
        script = Path(__file__).resolve().parents[1] / "docs/library/helpers/displacement.py"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.json"
            cmd = [sys.executable, "-B", script, path]
            path.write_text(json.dumps(dict(before=self.start, after=self.end,
                                            requested=[0, -2.5], stationary=["pin"])), encoding="utf-8")
            data = json.loads(subprocess.check_output(cmd))
            self.assertEqual(data["points"]["tip"]["error_xy"], [0, 2.5])
            path.write_text('{"before":{"x":[1,2],"x":[3,4]}}', encoding="utf-8")
            result = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Duplicate JSON field", result.stderr)


if __name__ == "__main__":
    unittest.main()

