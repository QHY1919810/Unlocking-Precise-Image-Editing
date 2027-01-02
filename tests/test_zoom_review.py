"""Synthetic evidence only. A real acceptance service must use trusted tool output."""
import base64
import io
import tempfile
import unittest
from pathlib import Path

from tools import zoom_review as gate

try:
    from PIL import Image
except ImportError:
    Image = None


def record(manifest, name, raw):
    return dict(event="result-" + name, type="tool_result", challenge=manifest["challenge"],
                reviewer=manifest["reviewer"], card=name,
                output=dict(type="image", mime="image/png",
                            data=base64.b64encode(raw).decode("ascii")))


def lines(events):
    return [gate.encode(item) + b"\n" for item in events]


def decision(manifest, checklist):
    for number, note in enumerate(checklist["items"].values()):
        note.update(status="pass", observation=f"Fixture stripe {number} remains aligned")
    return dict(type="review", event="final", challenge=manifest["challenge"],
                reviewer=manifest["reviewer"], **checklist)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        payload = b"\x89PNG\r\n\x1a\n"
        self.plan = dict(challenge="challenge", reviewer="review-service", cards={})
        self.events = []
        for key in ("first", "second"):
            raw = payload + key.encode()
            self.plan["cards"][key] = dict(sha256=gate.digest(raw))
            self.events.append(record(self.plan, key, raw))
        sheet = gate.evidence(self.plan, lines(self.events), checklist=True)
        self.notes = decision(self.plan, sheet)

    def test_proof_requires_the_returned_bytes(self):
        proof = gate.evidence(self.plan, lines(self.events + [self.notes]))
        self.assertEqual(len(proof["delivered"]), 2)
        for change in (dict(type="message"), dict(reviewer="generator"),
                       dict(challenge="old"), dict(output={"seen": True}),
                       dict(output=self.events[1]["output"]), dict(card="unlisted")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate.evidence(self.plan, lines([dict(self.events[0], **change), self.events[1]]),
                              checklist=True)

    def test_missing_duplicate_late_and_stale(self):
        for events in (self.events[:1], self.events, self.events + [self.events[0]],
                       [self.notes] + self.events, self.events + [self.notes, self.notes],
                       self.events + [dict(self.notes, ticket="expired")],
                       self.events + [dict(self.notes, unresolved=["edge"])],
                       self.events + [dict(self.notes, items={})],
                       self.events + [dict(self.notes, status="fail")]):
            with self.assertRaises(ValueError):
                gate.evidence(self.plan, lines(events))
        with self.assertRaises(ValueError):
            gate.evidence(self.plan, lines(self.events[:1]), checklist=True)
        with self.assertRaises(ValueError):
            gate.parse(b'{"status":"fail","status":"pass"}')

    def test_per_card_observations(self):
        for update in (dict(status="fail"), dict(status="uncertain"), dict(observation="seen"),
                       dict(observation=" FIXTURE stripe 0 remains aligned! ")):
            items = self.notes["items"].copy()
            items["second"] = dict(items["second"], **update)
            with self.assertRaises(ValueError):
                gate.evidence(self.plan, lines(self.events + [dict(self.notes, items=items)]))

    def test_large_area_coverage(self):
        boxes = list(gate.tiles((0, 0, 467, 357)))
        self.assertEqual(len(boxes), len(set(boxes)))
        covered = set()
        for x, y, u, v in boxes:
            self.assertTrue(0 <= x < u <= 467 and 0 <= y < v <= 357)
            covered.update((i, j) for i in range(x, u) for j in range(y, v))
        self.assertEqual(len(covered), 467*357)
        self.assertEqual(len(list(gate.tiles((0, 0, 220, 180)))), 1)


@unittest.skipIf(Image is None, "Requires Pillow")
class RenderingTests(unittest.TestCase):
    @staticmethod
    def png(im):
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root / "cards"
        self.stream = root / "events"
        self.spec = dict(task="synthetic", attempt="revision-a", author="editor",
                         reviewer="inspector", regions=[
                             dict(role="target", name="stripe", box=[1, 1, 4, 3]),
                             dict(role="protect", name="corner", box=[6, 4, 8, 6])])
        im = Image.new("RGB", (8, 6))
        self.before = self.png(im)
        im.putpixel((1, 1), (255, 0, 0))
        im.putpixel((7, 5), (0, 10, 0))
        self.args = (gate.encode(self.spec), self.before, self.png(im), self.path)
        self.pin = gate.prepare(*self.args)["plan"]
        self.plan = gate.parse((self.path / "plan.json").read_bytes())
        self.events = [record(self.plan, k, (self.path / (k + ".png")).read_bytes())
                       for k in self.plan["cards"]]
        self.stream.write_bytes(b"".join(lines(self.events)))

    def run_check(self, action, anchor=None):
        return gate.check(*self.args, self.pin, self.stream, action=action, anchor=anchor)

    def seal(self):
        notes = decision(self.plan, self.run_check("checklist"))
        with self.stream.open("ab") as f:
            f.write(gate.encode(notes) + b"\n")
        return self.run_check("seal")["receipt"]

    def test_aligned_crops_and_mandatory_checks(self):
        self.assertEqual([v["name"] for v in self.plan["cards"].values()],
                         ["stripe", "corner", "peak", "outside"])
        with Image.open(self.path / "view-0001.png") as card:
            self.assertEqual(card.size, (14, 4))
            self.assertEqual(card.getpixel((0, 0)), (0, 0, 0))
            self.assertEqual(card.getpixel((9, 1)), (255, 0, 0))
        same, _ = gate.build(self.args[0], self.before, self.before, "fresh")
        self.assertEqual(len(same["cards"]), 2)

    def test_independent_request_and_regions(self):
        for patch in (dict(author="inspector"), dict(regions=[]),
                      dict(regions=self.spec["regions"][:1]),
                      dict(regions=self.spec["regions"] + [
                          dict(name="bad", role="inspect", box=[-1, 0, 1, 2])])):
            with self.assertRaises(ValueError):
                gate.build(gate.encode(dict(self.spec, **patch)), self.before, self.before, "fresh")
        with self.assertRaises(ValueError):
            gate.build(self.args[0], self.before, self.png(Image.new("RGB", (7, 6))), "fresh")

    def test_recheck_and_no_overwrite(self):
        anchor = self.seal()
        self.assertEqual(self.run_check("verify", anchor)["receipt"], anchor)
        with self.assertRaises(FileExistsError):
            self.run_check("seal")
        with self.assertRaises(ValueError):
            self.run_check("verify", "wrong")
        for path in (self.path / "view-0001.png", self.path / "plan.json",
                     self.path / "receipt.json", self.stream):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                self.run_check("verify", anchor)
            path.write_bytes(original)

    def test_rebinding_fails(self):
        anchor = self.seal()
        req, a, b, folder = self.args
        for request, old, new in ((req, b, b), (req, a, a),
                                  (gate.encode(dict(self.spec, attempt="revision-b")), a, b),
                                  (gate.encode(dict(self.spec, regions=self.spec["regions"][::-1])), a, b)):
            with self.assertRaises(ValueError):
                gate.check(request, old, new, folder, self.pin, self.stream,
                           action="verify", anchor=anchor)
        other = folder.parent / "retry"
        other_pin = gate.prepare(req, a, b, other)["plan"]
        with self.assertRaises(ValueError):
            gate.check(req, a, b, other, other_pin, self.stream, action="verify", anchor=anchor)

    def test_edited_observation_after_seal(self):
        anchor = self.seal()
        self.stream.write_bytes(self.stream.read_bytes().replace(b"stripe 1", b"stripe 9"))
        with self.assertRaises(ValueError):
            self.run_check("verify", anchor)

    def test_missing_receipt_or_tool_record(self):
        anchor = self.seal()
        (self.path / "receipt.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_check("verify", anchor)
        self.stream.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_check("verify", anchor)
