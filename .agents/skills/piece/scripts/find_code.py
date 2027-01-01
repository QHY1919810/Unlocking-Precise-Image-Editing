"""Find PIECE trial sources. Print data only. Never import or execute archived programs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import urllib.request

SKILL = Path(__file__).resolve().parents[1]
SITE = "https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/library/"


def resolve(data, words, collection=None, case=None, revision=None):
    for item in data["cases"]:
        group = item["archive"].rsplit("-", 1)[0]
        if collection and collection != group or case and case != item["id"]:
            continue
        if revision and revision not in item["revisions"]:
            continue
        text = " ".join([item["id"], group, *item["tags"], *item["features"]]).casefold()
        if all(w.casefold() in text for w in words):
            yield {**item, "collection": group, "url": SITE + item["archive"]}


def read_pack(info, directory, download=False):
    name = info["file"]
    if not re.fullmatch(r"[a-z0-9-]+\.tar\.xz", name):
        raise ValueError("Invalid archive name")
    path = directory / name
    if path.is_file():
        blob = path.read_bytes()
    elif download:
        with urllib.request.urlopen(SITE + name, timeout=45) as response:
            blob = response.read(info["bytes"] + 1)
    else:
        raise ValueError("Use a PIECE checkout, --library DIR or --download for one verified pack.")
    if len(blob) != info["bytes"] or hashlib.sha256(blob).hexdigest() != info["sha256"]:
        raise ValueError("Unexpected archive size or SHA-256. Check the skill and library versions.")
    return blob


def inspect(blob, case, revision):
    prefix = case + "/" + revision + "/"
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz") as pack:
        def read(name):
            member = pack.getmember(prefix + name)
            if not member.isfile() or member.size > 2_000_000:
                raise ValueError("Unexpected member")
            return pack.extractfile(member).read()
        source = read("program.py")
        meta = json.loads(read("metadata.json"))
    if hashlib.sha256(source).hexdigest() != meta["sha256"]:
        raise ValueError("Source hash mismatch")
    return source, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keywords", nargs="*", help="Match all terms, e.g. chart recolor or 平移")
    p.add_argument("--collection")
    p.add_argument("--case", help="Exact case name, e.g. paint_0046")
    p.add_argument("--revision", help="Exact revision, e.g. B001")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--json", action="store_true")
    p.add_argument("--show", action="store_true", help="Print the specified revision as source text")
    p.add_argument("--download", action="store_true", help="Allow downloading the selected pack for --show")
    p.add_argument("--library", type=Path, default=SKILL.parents[2] / "docs/library" if len(SKILL.parents) > 2 else Path("docs/library"))
    args = p.parse_args()
    catalog = json.loads((SKILL / "references/library.json").read_bytes())
    packs = {a["file"]: a for a in catalog["archives"]}
    results = list(resolve(catalog, args.keywords, args.collection, args.case, args.revision))
    results.sort(key=lambda x: (x['collection'].startswith(('early-', 'comparison-', 'development-')), not x.get("choice"), x['id']))
    if args.show:
        if not args.case or not args.revision or len(results) != 1:
            p.error("--show requires --case and --revision with exactly one match. Add --collection for overlapping IDs.")
        row = results[0]
        try:
            blob = read_pack(packs[row["archive"]], args.library, args.download)
            raw, meta = inspect(blob, args.case, args.revision)
        except (OSError, ValueError, tarfile.TarError, KeyError) as error:
            p.error(str(error))
        source = raw.decode("utf-8-sig")
        print(json.dumps({"case": row, "revision": args.revision, "metadata": meta, "source": source},
                         ensure_ascii=False) if args.json else source, end="\n" if args.json else "")
        return
    if args.limit < 1:
        p.error("Use a positive --limit")
    found = results[:args.limit]
    if args.json:
        print(json.dumps({"total": len(results), "cases": found,
                          "archives": [a for a in catalog["archives"] if any(x["archive"] == a["file"] for x in found)]}, ensure_ascii=False))
        return
    print(len(results), "matching case groups")
    for x in found:
        print(x["collection"], x["id"], len(x["revisions"]), "sources", "choice:", x.get("choice", "unmarked"))
        print("  ", " ".join(x["tags"]), "·", x["url"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
