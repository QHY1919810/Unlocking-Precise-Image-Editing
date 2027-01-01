"""Search reusable functions identified in completed PIECE trials. Never execute a trial."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from find_code import SKILL, inspect, read_pack, resolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("words", nargs="*", help="Match task, collection, function, case or dependency")
    p.add_argument("--show", metavar="ID", help="Read a single function's original source with verified provenance")
    p.add_argument("--library", type=Path, default=SKILL.parents[2] / "docs/library" if len(SKILL.parents) > 2 else Path("docs/library"))
    p.add_argument("--download", action="store_true", help="Allow fetching the matching public archive for --show")
    p.add_argument("--json", action="store_true")
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()
    if args.limit < 1:
        p.error("Use a positive --limit")
    data = json.loads((SKILL / "references/learned.json").read_bytes())
    hits = [x for x in reversed(data["skills"])
            if (not args.show or x["id"] == args.show)
            and all(w.casefold() in json.dumps(x, ensure_ascii=False).casefold() for w in args.words)]
    if args.show:
        if len(hits) != 1:
            p.error("Choose one published skill ID")
        x = hits[0]
        lib = json.loads((SKILL / "references/library.json").read_bytes())
        match, = resolve(lib, [], x["collection"], x["case"], x["revision"])
        pack = next(a for a in lib["archives"] if a["file"] == match["archive"])
        try:
            blob = read_pack(pack, args.library, args.download)
            raw, meta = inspect(blob, x["case"], x["revision"])
        except (OSError, ValueError, KeyError) as exc:
            p.error(str(exc))
        if meta["sha256"] != x["program_sha256"] or hashlib.sha256(raw).hexdigest() != x["program_sha256"]:
            p.error("Wrong source for this function")
        start, end = x["lines"]
        x["source"] = "\n".join(raw.decode("utf-8-sig").splitlines()[start - 1:end])
    if args.json:
        print(json.dumps({"total": len(hits), "skills": hits[:args.limit]}, ensure_ascii=False))
        return
    print(len(hits), "matching functions. Static excerpts may require enclosing variables.")
    for x in hits[:args.limit]:
        print(x["id"], x["name"], "·", x["title"], "·", x["name_zh"])
        print(x["collection"], x["case"], x["revision"], "lines", *x["lines"])
        print("External names:", ", ".join(x["requires"]) or "none")
        print(x["tip"])
        if "source" in x:
            print(x["source"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
