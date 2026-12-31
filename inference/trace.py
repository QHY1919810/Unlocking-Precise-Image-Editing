"""Inspect the recorded self-review of C3-Edit item 1187 using only Python."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = HERE / "benchmarks" / "c3_0049"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(programs):
    criteria = read(CASE / "requirements.csv")
    checks = [r["id"] for r in criteria]
    saved = read(CASE / "reviews.csv")
    expected = read(HERE.parent / "analysis" / "review_trace.csv")
    by_round = {p["revision"]: p for p in programs if p["case"] == "c3_0049"}
    if len(set(checks)) != 20 or len(saved) != 34 or len(by_round) != 34:
        raise ValueError("Incomplete trace")
    for row, counts in zip(saved, expected, strict=True):
        rid = row["revision"]
        p = by_round[rid]
        observed = [row[c] for c in checks]
        if (rid != f"B{int(counts['attempt']):03d}" or
                set(observed) - {"pass", "fail", "uncertain"} or
                p["output_sha256"] != row["output_sha256"] or
                observed.count("pass") != int(counts["passed"]) or
                len(observed) != int(counts["total"]) or
                row["selected"] != counts["selected"] or
                (p["status"] == "selected") != (row["selected"] == "1")):
            raise ValueError(f"Trace mismatch at {rid}")
    return criteria, saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", nargs=2, metavar=("EARLIER", "LATER"))
    p.add_argument("--zh", action="store_true", help="Show the original Chinese criteria")
    args = p.parse_args()
    criteria, rows = audit(json.loads((HERE / "manifest.json").read_bytes())["programs"])
    by_id = {r["revision"]: r for r in rows}
    if args.compare:
        if any(k not in by_id for k in args.compare):
            p.error("Choose two recorded revisions. B021 produced no image.")
        a, b = [by_id[k] for k in args.compare]
        print(*args.compare, sep=" -> ")
        for item in criteria:
            k = item["id"]
            if a[k] != b[k] or b[k] != "pass":
                label = item["original_zh" if args.zh else "english_summary"]
                print(f"{k}: {a[k]} -> {b[k]} | {label}")
        return
    print("C3-Edit 1187  |  self-review  |  * selected")
    print("        passes    r1 through r20  (+ pass, - fail, ? uncertain)")
    symbols = {"pass": "+", "fail": "-", "uncertain": "?"}
    for row in rows:
        marks = "".join(symbols[row[c["id"]]] for c in criteria)
        selected = "*" if row["selected"] == "1" else " "
        print(f"{row['revision']} {selected}  {marks.count('+'):2d}/20    {marks}")


if __name__ == "__main__":
    main()
