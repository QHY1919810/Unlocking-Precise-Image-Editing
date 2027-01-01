"""Read bilingual PIECE method cards and the associated NumPy source offline."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

FILES = Path(__file__).resolve().parents[1] / "references"


def implementation(card, data):
    if not card["function"]:
        return None
    info = next(a for a in data["archives"] if a["file"] == "operators.tar.xz")
    raw = (FILES / "operators.tar.xz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError("Unexpected operator pack")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as z:
        item = z.getmember(card["file"])
        if not item.isfile() or item.size > 1_000_000:
            raise ValueError("Unexpected source member")
        source = z.extractfile(item).read().decode("utf-8-sig")
    name = card["function"].split(".")[-1]
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, fn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terms", nargs="*")
    parser.add_argument("--id", help="Exact card number, e.g. 02")
    parser.add_argument("--code", action="store_true", help="Only cards with implementations")
    parser.add_argument("--show", action="store_true", help="Include function definitions as text")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = json.loads((FILES / "operators.json").read_bytes())
    results = []
    for c in data["cards"]:
        if args.id and c["id"] != args.id.zfill(2) or args.code and not c["file"]:
            continue
        if not all(word.casefold() in " ".join(str(v) for v in c.values()).casefold() for word in args.terms):
            continue
        if args.show:
            c["definition"] = implementation(c, data)
        results.append(c)
    if args.json:
        print(json.dumps({"scope": data["scope"], "cards": results}, ensure_ascii=False))
        return
    for c in results:
        print(c["id"], c["title"], "·", c["name"])
        print(c["function"] or "Method note", "·", c["mode"])
        if args.show or args.id:
            for key in ("when", "method", "evidence", "caveat", "trial"):
                print(c[key])
            if c.get("definition"):
                print(c["file"])
                print(c["definition"])
    if not results:
        print("Try a shorter term, such as text, lighting, 文字 or 光照.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
