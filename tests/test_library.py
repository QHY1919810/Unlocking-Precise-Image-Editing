"""Smoke tests for the downloadable skill, source readers and the public web catalog."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/piece"
LIB = ROOT / "docs/library"


def read(script, *args):
    return subprocess.check_output([sys.executable, "-X", "utf8", "-B", str(script), *args], cwd=ROOT)


class LibraryTests(unittest.TestCase):
    def test_portable_skill(self):
        with TemporaryDirectory() as tmp:
            with ZipFile(ROOT / "docs/files/piece.zip") as z:
                z.extractall(tmp)
            scripts = Path(tmp) / "piece/scripts"
            methods = json.loads(read(scripts / "find_method.py", "--show", "--json"))["cards"]
            self.assertEqual(len(methods), 44)
            self.assertEqual(sum(bool(m["definition"]) for m in methods), 24)
            cards = json.loads(read(scripts / "find_method.py", "字形", "--json"))["cards"]
            self.assertIn("02", [x["id"] for x in cards])
            results = json.loads(read(scripts / "find_code.py", "图表", "换色", "--json", "--limit", "100"))
            self.assertIn("chart_0003", [x["id"] for x in results["cases"]])
            cmd = ["--case", "paint_0046", "--revision", "B001", "--show", "--library", str(LIB)]
            item = json.loads(read(scripts / "find_code.py", *cmd, "--json"))
            self.assertEqual(item["metadata"]["evidence"], "recorded")
            expected = ROOT / "inference/benchmarks/paint_0046/B001/program.py"
            self.assertEqual(item["source"].splitlines(), expected.read_text(encoding="utf-8-sig").splitlines())
            faulty = Path(tmp) / item["case"]["archive"]
            faulty.write_bytes(b"bad archive")
            result = subprocess.run([sys.executable, str(scripts / "find_code.py"), *cmd[:-1], tmp],
                                    capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"SHA-256", result.stderr)

    def test_historical_search(self):
        helper = LIB / "helpers/lookup.py"
        hit = json.loads(read(helper, "heart", "shift", "--json"))["records"][0]
        self.assertTrue(read(helper, "--show", hit["path"]))
        snippets = LIB / "operators/lookup.py"
        hit = json.loads(read(snippets, "glint", "lighting", "--json"))[0]
        self.assertIn(b"def glint", read(snippets, "--show", hit["id"]))

    def test_downloads_and_task_pages(self):
        data = json.loads((LIB / "index.json").read_bytes())
        self.assertEqual(sum(len(x["revisions"]) for x in data["cases"]), data["revisions"])
        for c in data["cases"]:
            self.assertIn(c.get("choice", c["revisions"][0]), c["revisions"])
        for c in json.loads((ROOT / "docs/cases.json").read_bytes())["cases"]:
            self.assertTrue((ROOT / "docs/cases" / (c["id"] + ".html")).is_file())
        for path in ("index.html", "README.md", "operators/README.md", "helpers/README.md"):
            self.assertTrue((LIB / path).is_file())
