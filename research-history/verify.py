"""Check the street-scene archive offline, without running the model or OCR."""
import csv
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
TRIAL = ROOT / "2026-12-24"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(value):
    return re.sub(r"\s+", "", value.replace("．", ".").upper())


def main():
    checked = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and path not in checked, name)
        require(digest(path) == expected, f"File differs: {name}")
        checked.add(path)

    audit = TRIAL / "audit"
    runs = {}
    for name, start in (("A", 1), ("D1", 23), ("D2", 27), ("D3", 27)):
        run = json.loads((audit / f"{name}.json").read_bytes())
        runs[name] = run
        log = (audit / f"{name}.log").read_text(encoding="utf-8")
        require(run["name"] == name and run["start"] == start, name)
        require(run["sha256"] == digest(TRIAL / f"{name}.png"), f"Output: {name}")
        for field in ("model", "seed", "cfg", "noise", "cond", "prompt", "sigma", "size"):
            require(run[field] == runs["A"][field], f"{name} differs in {field}")
        require(f"BEGIN {name} {start} {run['first']}" in log, f"Log start: {name}")
        require(f"DONE {name} " in log, f"Log end: {name}")
        steps = run["steps"]
        require([s["n"] for s in steps] == list(range(start, 29)), f"Steps: {name}")
        state = runs["A"]["steps"][start - 1]["before"]
        require(run["first"] == state, f"Starting state: {name}")
        for step in steps:
            require(step["before"] == state, f"State link: {name} step {step['n']}")
            state = step["after"]

    targets = json.loads((audit / "targets.json").read_bytes())
    with (TRIAL / "fixed-box.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(targets) == len(rows) == 28, "Expected 28 text regions")
    for i, (target, row) in enumerate(zip(targets, rows), 1):
        require(row["id"] == str(i) and row["reference"] == target[2], f"Region {i}")
    for name, expected in (("source", 26), ("A", 5), ("D1", 10), ("D2", 4), ("D3", 8)):
        count = sum(normalized(r[name]) == normalized(r["reference"]) for r in rows)
        require(count == expected, f"OCR count: {name}")
    print(f"Verified {len(checked)} files, four output records and 28 text regions.")


if __name__ == "__main__":
    main()
