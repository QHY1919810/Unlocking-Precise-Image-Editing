"""Find PIECE experiments from the bundled bilingual catalog. Python 3.10+."""

import argparse
import json
import shlex
import sys
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "references/cases.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keywords", nargs="*", help="Case-insensitive terms, all required")
    parser.add_argument(
        "--gpus", type=int, choices=(1, 2), help="Required GPU count for the default revision"
    )
    parser.add_argument("--bundled", action="store_true", help="Require an included source image")
    parser.add_argument("--json", action="store_true", help="Print a filtered JSON catalog")
    args = parser.parse_args()
    data = json.loads(CATALOG.read_bytes())

    def matches(c):
        hay = " ".join(
            [c["id"], c["group"], c["task_en"], c["task_zh"], *c["tags"], c["default"]["revision"]]
        ).casefold()
        return (
            (not args.gpus or args.gpus == c["default"]["gpus"])
            and (not args.bundled or c["input"] is not None)
            and all(w.casefold() in hay for w in args.keywords)
        )

    data["cases"] = [c for c in data["cases"] if matches(c)]
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if not data["cases"]:
        print("No match. Try fewer terms or remove the GPU filter.")
    for c in data["cases"]:
        r = c["default"]
        print(f"{c['id']}/{r['revision']}  {r['status']}  {r['gpus']} GPU(s) for generation")
        print(c["task_en"], "/", c["task_zh"])
        print("Code:", r["program"])
        print("Request:", r["request"])
        print("Input:", c["input"] or "Original required, SHA-256 " + c["source_sha256"])
        print("Reference:", r["reference"] or "No preview included")
        print("Check only:", shlex.join(r["check_argv"]), "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
