import ast
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from docs.library.research.lookup import main, search


ROOT = Path(__file__).resolve().parents[1]


class SharedResearchTests(unittest.TestCase):
    def test_structure_and_targets(self):
        cards = json.loads((ROOT / "docs/library/research/entries.json").read_text(encoding="utf-8"))
        self.assertEqual(search(), cards)
        self.assertEqual(len({c["id"] for c in cards}), len(cards))
        for card in cards:
            with self.subTest(entry=card["id"]):
                self.assertEqual(card["scope"], "offline")
                for key in ("problem", "when", "method", "limits", "check", "evidence"):
                    self.assertTrue(card[key].strip())
                self.assertTrue(card["keywords"] and card["callables"])
                for target in card["callables"]:
                    prefix, module, name = target.rsplit(".", 2)
                    self.assertEqual(prefix, "docs.library.operators")
                    self.assertTrue(module.isidentifier())
                    path = ROOT / "docs/library/operators" / (module + ".py")
                    functions = ast.parse(path.read_text(encoding="utf-8")).body
                    self.assertIn(name, [n.name for n in functions if isinstance(n, ast.FunctionDef)])
                    self.assertEqual(card["tests"], "tests/test_" + module + ".py")
                    self.assertEqual(card["guide"], "docs/library/operators/" + module.upper() + ".md")
                    for key in ("guide", "tests"):
                        self.assertIn(name, (ROOT / card[key]).read_text(encoding="utf-8"))

    def test_retrieval(self):
        for query, expected in (("texture DRIFT", "texture"), ("显露 背景", "reveal"),
                                ("checked_refresh", "prefix"), ("断链", "drift"),
                                ("contact arc", "impact"), ("飞机", "marking"),
                                ("倒影 断带", "reflection"), ("hand occlusion", "visibility"),
                                ("动量", "moment"), ("helicopter facade", "facade"),
                                ("helicopter guidance", "overlap"), ("镜内 图案", "mirror"),
                                ("空腔 远缘", "cavity"), ("高光 紫闪", "cast"),
                                ("lamp dimming", "dimming"), ("重试 成本", "retry"),
                                ("跨块 并集", "packing"), ("KV budget", "sampling"),
                                ("笔画 间隙", "lettering"), ("stroke gap", "lettering"),
                                ("投影 对齐", "rowcheck"), ("bf16 rows", "rowcheck")):
            with self.subTest(query=query):
                self.assertEqual([c["id"] for c in search([query])], [expected])
        self.assertEqual(search(["texture"], entry_id="reveal"), [])
        self.assertEqual(search(entry_id="pre"), [])
        self.assertTrue({"facade", "overlap"} <= {c["id"] for c in search(["helicopter"])})

    def test_scope(self):
        with patch.object(Path, "read_text", return_value='[{"scope":"hypothesis"}]'):
            self.assertEqual(search(), [])

    def test_command(self):
        for key in ("texture", "unknown"):
            output = io.StringIO()
            with patch("sys.argv", ["lookup.py", "--id", key, "--json"]), redirect_stdout(output):
                main()
            self.assertEqual(json.loads(output.getvalue()), search(entry_id=key))
