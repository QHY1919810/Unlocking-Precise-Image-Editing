"""Independent zoom review for new edits. The acceptance service owns all inputs."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import secrets
import sys
import unicodedata


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def parse(data):
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(obj, dict), "Expected a JSON object")
    return obj


def label(value):
    require(isinstance(value, str) and value.strip() == value and value, "Missing identifier")
    return value


def tiles(box):
    # Overlap neighboring tiles without dropping thin edges.
    x, y, right, bottom = box
    def spans(start, stop, length):
        last = max(start, stop-length)
        yield from range(start, last, length-32)
        yield last

    for top in spans(y, bottom, 192):
        for left in spans(x, right, 240):
            yield left, top, min(right, left+240), min(bottom, top+192)


def regions(spec, before, after):
    from PIL import Image, ImageChops, ImageDraw

    width, height = before.size
    require(after.size == before.size, "The two inputs must use the same pixel grid")
    entries = spec["regions"]
    require(isinstance(entries, list) and entries, "Missing mandatory regions")
    seen = set()
    roles = set()
    outside = Image.new("L", before.size, 255)
    for entry in entries:
        name, role, box = label(entry["name"]), entry["role"], entry["box"]
        require(role in ("target", "protect", "inspect") and name not in seen,
                "Invalid role or duplicate region name")
        require(isinstance(box, list) and len(box) == 4 and all(type(i) is int for i in box),
                "Use four integer pixel edges")
        x, y, right, bottom = box
        require(0 <= x < right <= width and 0 <= y < bottom <= height,
                "Region outside the image")
        seen.add(name)
        roles.add(role)
        if role == "target":
            ImageDraw.Draw(outside).rectangle((x, y, right-1, bottom-1), fill=0)
        for rect in tiles(box):
            yield name, role, rect
    require({"target", "protect"} <= roles, "Require a target and a preservation check")

    r, g, b = ImageChops.difference(before, after).split()
    change = ImageChops.lighter(r, ImageChops.lighter(g, b))
    for name, field in (("peak", change), ("outside", ImageChops.darker(change, outside))):
        high = field.getextrema()[1]
        if high:
            pos = field.tobytes().index(high)
            y, x = divmod(pos, width)
            yield name, "automatic", (max(0, x-80), max(0, y-64),
                                      min(width, x+81), min(height, y+65))


def build(request, original, candidate, challenge):
    from PIL import Image, PngImagePlugin

    spec = parse(request)
    for field in ("task", "attempt", "author", "reviewer"):
        label(spec[field])
    require(spec["author"].casefold() != spec["reviewer"].casefold(),
            "Use an independent review identity")

    def load(data):
        with Image.open(io.BytesIO(data)) as im:
            require(im.format == "PNG" and im.mode == "RGB" and not im.is_animated,
                    "Use single-frame RGB PNG inputs")
            require(im.getexif().get(274, 1) == 1, "Normalize orientation before review")
            return im.copy()

    before, after = load(original), load(candidate)
    manifest = dict(version=1, challenge=challenge, task=spec["task"], attempt=spec["attempt"],
                    reviewer=spec["reviewer"], request=digest(request), original=digest(original),
                    candidate=digest(candidate), cards={})
    images = {}
    for n, (name, role, box) in enumerate(regions(spec, before, after), 1):
        key = f"view-{n:04d}"
        w, h = box[2]-box[0], box[3]-box[1]
        pair = Image.new("RGB", (4*w+2, 2*h), (128, 128, 128))
        for image, offset in ((before, 0), (after, 2*w+2)):
            crop = image.crop(box).resize((2*w, 2*h), Image.Resampling.NEAREST)
            pair.paste(crop, (offset, 0))
        buf = io.BytesIO()
        info = PngImagePlugin.PngInfo()
        info.add_text("review", challenge + "/" + key)
        pair.save(buf, format="PNG", pnginfo=info)
        images[key] = buf.getvalue()
        manifest["cards"][key] = dict(name=name, role=role, box=list(box), sha256=digest(images[key]))
    return manifest, images


def exclusive(path, data):
    with path.open("xb") as f:
        f.write(data)


def prepare(request, original, candidate, folder):
    manifest, images = build(request, original, candidate, secrets.token_hex(16))
    folder.mkdir(parents=True, exist_ok=False)
    for key, data in images.items():
        exclusive(folder / (key + ".png"), data)
    raw = encode(manifest)
    exclusive(folder / "plan.json", raw)
    return dict(plan=digest(raw), challenge=manifest["challenge"], cards=list(images))


def check_notes(cards, notes):
    require(isinstance(notes, dict) and notes.keys() == cards.keys(), "Incomplete observations")
    distinct = set()
    for key, note in notes.items():
        require(isinstance(note, dict) and set(note) == {"status", "observation"},
                f"Invalid note for {key}")
        require(note["status"] == "pass", f"Unresolved card {key}")
        text = note["observation"]
        require(isinstance(text, str), f"Missing observation for {key}")
        words = unicodedata.normalize("NFKC", text).casefold()
        normalized = "".join(c for c in words if c.isalnum())
        require(len(normalized) >= 8 and normalized not in distinct,
                f"Short or repeated observation for {key}")
        distinct.add(normalized)


def evidence(manifest, ledger, *, checklist=False):
    """Read actual returned image bytes from a trusted, review-specific event stream."""
    cards = manifest["cards"]
    delivered = {}
    ids = set()
    decision = None
    decision_digest = None
    for line in ledger:
        event = parse(line)
        require(event["challenge"] == manifest["challenge"] and
                event["reviewer"] == manifest["reviewer"], "Wrong review session")
        eid = label(event["event"])
        require(eid not in ids and decision is None, "Replay or event after decision")
        ids.add(eid)
        if event["type"] == "tool_result":
            require(set(event) == {"event", "type", "challenge", "reviewer", "card", "output"},
                    "Unexpected tool result fields")
            key = label(event["card"])
            require(key in cards and key not in delivered, "Unexpected or repeated card")
            output = event["output"]
            require(isinstance(output, dict) and set(output) == {"type", "mime", "data"} and
                    output.get("type") == "image" and
                    output.get("mime") == "image/png" and isinstance(output.get("data"), str),
                    "Expected a returned PNG payload")
            data = base64.b64decode(output["data"], validate=True)
            require(data.startswith(b"\x89PNG\r\n\x1a\n") and
                    digest(data) == cards[key]["sha256"], f"Image mismatch for {key}")
            delivered[key] = dict(event=eid, result=digest(line))
        else:
            require(event["type"] == "review" and delivered.keys() == cards.keys(),
                    "Review before delivery or unrecognized event")
            require(set(event) == {"event", "type", "challenge", "reviewer", "ticket",
                                   "items", "unresolved"}, "Unexpected decision fields")
            decision = event
            decision_digest = digest(line)

    missing = sorted(cards.keys() - delivered.keys())
    require(not missing, "Missing images " + ", ".join(missing))
    ticket = digest(encode([manifest, delivered]))
    if checklist:
        require(decision is None, "Review already recorded")
        return dict(ticket=ticket, items={key: dict(status="", observation="") for key in cards},
                    unresolved=[])
    require(decision is not None and decision["ticket"] == ticket, "Missing or stale decision")
    require(decision["unresolved"] == [], "Unresolved concerns")
    check_notes(cards, decision["items"])
    return dict(ticket=ticket, delivered=delivered, decision=decision, decision_record=decision_digest)


def check(request, original, candidate, folder, plan, events, *, action, anchor=None):
    raw = (folder / "plan.json").read_bytes()
    require(digest(raw) == plan, "Plan changed")
    manifest, images = build(request, original, candidate, parse(raw)["challenge"])
    require(encode(manifest) == raw, "Input, request or crop plan changed")
    for key, data in images.items():
        require((folder / (key + ".png")).read_bytes() == data, f"Modified card {key}")
    with events.open("rb") as ledger:
        result = evidence(manifest, ledger, checklist=action == "checklist")
    if action == "checklist":
        return result
    sealed = encode(dict(plan=plan, review=result))
    path = folder / "receipt.json"
    if action == "seal":
        exclusive(path, sealed)
    else:
        require(action == "verify" and anchor == digest(sealed), "Wrong receipt anchor")
        require(path.read_bytes() == sealed, "Sealed evidence changed")
    return dict(receipt=digest(sealed), candidate=manifest["candidate"],
                task=manifest["task"], attempt=manifest["attempt"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "checklist", "seal", "verify"))
    for field in ("request", "original", "candidate", "folder"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--plan")
    parser.add_argument("--anchor")
    args = parser.parse_args()
    inputs = (args.request.read_bytes(), args.original.read_bytes(), args.candidate.read_bytes(),
              args.folder)
    if args.action == "prepare":
        result = prepare(*inputs)
    else:
        require(args.events and args.plan, "Supply the protected event stream and pinned plan")
        result = check(*inputs, args.plan, args.events, action=args.action, anchor=args.anchor)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, ImportError) as exc:
        sys.exit(f"Zoom review blocked ({exc})")
