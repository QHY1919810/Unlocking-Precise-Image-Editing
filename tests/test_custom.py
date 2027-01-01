"""Exercise the real CPU preflight and simulate only the expensive sampling step."""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import piece

ASSETS = piece.HERE.parent / "docs" / "assets"
HEART = ASSETS / "heart-input.png"


def simulate_gpu(args, source, folder, plan):
    shutil.copyfile(source, folder / "image.png")
    return {
        "program_sha256": piece.digest(folder / "program.py"),
        "request_sha256": piece.digest(folder / "request.json"),
        "source_sha256": piece.digest(source),
        "output_sha256": piece.digest(folder / "image.png"),
    }


class CustomStudy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "heart"
        self.edit = [
            "edit",
            "--image",
            HEART,
            "--instruction",
            "Move the heart right.",
            "--criterion",
            "Keep the background.",
            "--max-trials",
            "2",
        ]
        self.candidate = self.root / "candidate"
        self.revise = ["revise", "--candidate", self.candidate]
        self.select = ["select", "--round", "B000", "--reason", "Better preservation."]

    def cli(self, args, simulate=False):
        flags = ["--weights", "weights", "--diffsynth", ".backend"] if simulate else []
        argv = ["piece.py", *map(str, args), "--output", str(self.root), *flags]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            if simulate:
                with patch.object(piece, "replay", simulate_gpu):
                    piece.main()
            else:
                piece.main()

    def review(self, label):
        path = self.root / "rounds" / label / "review.json"
        review = piece.read(path)
        review["items"]["r1"].update(status="uncertain", evidence="Edge unclear.", zoom="Overlap.")
        review["items"]["r2"].update(status="pass", evidence="Background stable.")
        review.update(preservation="No drift.", regression="None.", critical_error=False)
        path.write_text(json.dumps(review), encoding="utf-8")

    def test_static_preflight(self):
        for gpus in ("1", "2"):
            self.cli([*self.edit, "--check-only", "--gpus", gpus])
            self.assertFalse(self.root.exists())
        with self.assertRaisesRegex(ValueError, "1280 x 960"):
            self.cli([*self.edit, "--image", ASSETS / "hangar-input.png", "--check-only"])
        with self.assertRaisesRegex(ValueError, "trials"):
            self.cli([*self.edit, "--max-trials", "0", "--check-only"])
        self.assertFalse(self.root.exists())

    def test_review_budget_and_selection(self):
        self.cli(self.edit, simulate=True)
        with self.assertRaisesRegex(ValueError, "new --output"):
            self.cli(self.edit, simulate=True)
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.cli([*self.revise, "--check-only"])
        self.review("B000")
        first = self.root / "rounds/B000"
        self.candidate.mkdir()
        # An executed candidate would raise immediately.
        (self.candidate / "program.py").write_bytes(
            (first / "program.py").read_bytes() + b'\nraise RuntimeError("unexpected execution")\n'
        )
        request = piece.read(first / "request.json")
        piece.write(self.candidate / "request.json", dict(request, pixels_off=True))
        self.cli([*self.revise, "--check-only"])
        self.assertFalse((self.root / "rounds/B001").exists())
        self.cli(self.revise, simulate=True)
        self.review("B001")
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.cli([*self.revise, "--check-only"])
        self.cli(self.select)
        choice = piece.read(self.root / "choice.json")
        self.assertEqual(choice["trials"], 2)
        self.assertEqual(choice["remaining"], ["r1"])
        self.assertEqual(choice["image"], "rounds/B000/image.png")
        with self.assertRaisesRegex(ValueError, "locked"):
            self.cli(self.select)

    def test_detect_changed_output(self):
        self.cli(self.edit, simulate=True)
        self.review("B000")
        (self.root / "rounds/B000/image.png").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Different bytes"):
            self.cli(self.select)
        self.assertFalse((self.root / "choice.json").exists())


if __name__ == "__main__":
    unittest.main()
