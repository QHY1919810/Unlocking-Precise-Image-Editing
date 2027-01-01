"""Use the same portable package that readers download from the project page."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


class SkillRelease(unittest.TestCase):
    def test_portable_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            with ZipFile(ROOT / "docs/files/piece.zip") as archive:
                archive.extractall(tmp)

            def search(*args):
                command = [sys.executable, "-B", "piece/scripts/find_cases.py", "--json", *args]
                return json.loads(subprocess.check_output(command, cwd=tmp))["cases"]

            (heart,) = search("心形平移", "--bundled", "--gpus", "1")
            self.assertEqual(heart["id"], "paint_0046")
            self.assertEqual(heart["default"]["revision"], "B001")
            self.assertEqual(search("heart", "--gpus", "2"), [])
            self.assertEqual(search("chart_0003", "--bundled"), [])
            self.assertEqual(search("chess"), search("移动棋子"))
            self.assertEqual(search("1187")[0]["default"]["revision"], "B018")
            self.assertEqual(search(), json.loads((ROOT / "docs/cases.json").read_bytes())["cases"])

    def test_manifest_coverage(self):
        data = json.loads((ROOT / "docs/cases.json").read_bytes())
        rows = json.loads((ROOT / "inference/manifest.json").read_bytes())["programs"]
        index = {(r["case"], r["revision"]): r for r in rows}
        found = set()
        for case in data["cases"]:
            for revision in [case["default"], *case["other_revisions"]]:
                key = (case["id"], revision["revision"])
                self.assertNotIn(key, found)
                found.add(key)
                row = index[key]
                self.assertEqual(revision["gpus"], row["gpus"])
                self.assertEqual(case["source_sha256"], row["source_sha256"])
                self.assertEqual(revision["status"], row["status"])
                self.assertTrue(revision["program"].endswith("/" + row["folder"] + "/program.py"))
                self.assertIn("--check-only", revision["check_argv"])
                self.assertEqual(bool(row["input"]), bool(case["input"]))
        self.assertEqual(found, set(index))

    def test_score_scope(self):
        data = json.loads((ROOT / "docs/scores.json").read_bytes())
        live = data["rolling_subsets"]
        ve = live["VeriEdit-Bench"]
        self.assertEqual(ve["cases"], ve["wins"] + ve["ties"] + ve["losses"])
        self.assertFalse(live["C3-Edit"]["paired"])
        for name in ("VeriEdit-Bench", "PaintBench"):
            pair = live[name]
            self.assertTrue(pair["paired"])
            self.assertAlmostEqual(
                pair["piece"] - pair["native"], pair["difference_points"], delta=0.021
            )
        self.assertEqual(data["analysis_snapshot"]["date"], "2026-12-31")

    def test_citation_matches_page(self):
        stories = (ROOT / "docs/stories.js").read_text(encoding="utf-8")
        citation = re.search(r"const citation = `([\s\S]+?)`;", stories)[1]
        self.assertEqual(citation, (ROOT / "docs/piece.bib").read_text(encoding="utf-8").strip())
