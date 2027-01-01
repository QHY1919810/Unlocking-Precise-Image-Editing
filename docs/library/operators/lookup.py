"""Inspect a historical function by ID or search dependencies. Requires Python 3.10+."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("words", nargs="*")
    parser.add_argument("--show", help="Print a function by ID as source text")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    items = json.loads((HERE / "snippets.json").read_bytes())
    if args.show:
        if not any(x["id"] == args.show for x in items):
            parser.error("Unknown excerpt ID")
        meta = json.loads((HERE / "index.json").read_bytes())["archives"]
        entry = next(x for x in meta if x["file"] == "fragments.tar.xz")
        raw = (HERE / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            parser.error("Archive checksum mismatch")
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as archive:
            member = archive.getmember("fragments/" + args.show + ".py.txt")
            if not member.isfile() or member.size > 1_000_000:
                parser.error("Invalid excerpt")
            print(archive.extractfile(member).read().decode("utf-8"))
        return
    matches = [x for x in items if all(w.casefold() in json.dumps(x, ensure_ascii=False).casefold()
                                       for w in args.words)]
    if args.json:
        print(json.dumps(matches, ensure_ascii=False))
    else:
        for x in matches:
            print(x["id"], x["name"], *x["tags"], "·", *x["requires"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
