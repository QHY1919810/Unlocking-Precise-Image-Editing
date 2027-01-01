"""Offline setup checks using tiny local fixtures. No CUDA, network or model needed."""

import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
import setup_assets

sys.path.pop(0)


class SetupTests(unittest.TestCase):
    def cli(self, file, *args):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "inference" / file), *args],
            capture_output=True,
            check=False,
            text=True,
            encoding="utf-8",
        )

    def test_plan_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.cli(
                "setup_assets.py",
                "--weights",
                str(root / "weights"),
                "--diffsynth",
                str(root / "backend"),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("https://huggingface.co/Qwen/"), 19)
            self.assertIn("57,715,129,034", result.stdout)
            self.assertEqual(list(root.iterdir()), [])

    def test_integrity_and_reuse(self):
        data = b"fixture bytes"
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "asset"
            args = ("https://example.org/file", path, len(data), hashlib.sha256(data).hexdigest())
            with patch.object(
                setup_assets, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(data)
            ) as get:
                with self.assertRaises(ValueError):
                    setup_assets.fetch(*args[:3], "0" * 64)
                self.assertFalse(path.exists())
                setup_assets.fetch(*args)
                self.assertEqual(path.read_bytes(), data)
                setup_assets.fetch(*args)
                path.write_bytes(b"x" * len(data))
                with self.assertRaises(ValueError):
                    setup_assets.fetch(*args)
                self.assertEqual(path.read_bytes(), b"x" * len(data))
                self.assertEqual(get.call_count, 2)

    def test_doctor_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            for case, expected in [("hangar", 1), ("c3_0049", 2)]:
                cmd = [
                    "doctor.py",
                    "--case",
                    case,
                    "--json",
                    "--skip-gpu",
                    "--weights",
                    tmp,
                    "--diffsynth",
                    tmp,
                ]
                result = self.cli(*cmd)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads(result.stdout)
                self.assertEqual(data["required_gpus"], expected)
                self.assertIsNone(data["devices"])
                self.assertFalse(data["ready"])
                self.assertEqual(len(data["missing_or_wrong_size"]), 19)
                self.assertEqual(self.cli(*cmd, "--strict").returncode, 1)


if __name__ == "__main__":
    unittest.main()
