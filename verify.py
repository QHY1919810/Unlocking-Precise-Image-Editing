"""Verify the frozen analysis companion with the Python 3.10+ standard library."""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
SCRIPTS = ("summarize", "chain_summary", "replay_summary", "examples", "reference_tables")


def require(predicate: bool, message: str) -> None:
    if not predicate:
        raise ValueError(message)


def check_files() -> list[Path]:
    files = []
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.parent == ANALYSIS and path.is_file(), f"Unexpected or missing file {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Changed file {name}")
        files.append(path)
    require(len(files) == len(set(files)) == 26, "Unexpected snapshot size")
    print(f"Verified {len(files)} analysis files against SHA256SUMS.")
    return files


def read_table(name: str) -> list[dict[str, str]]:
    with (ANALYSIS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def grouped_mean(rows: list[dict[str, str]], column: str) -> float:
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(float(row[column]))
    return mean(mean(values) for values in groups.values())


def check_results() -> None:
    expected = {
        "veriedit": (177, 22, 19.31, 80.26, 168, 8, 1),
        "paintbench": (293, 20, 5.60, 46.58, 283, 10, 0),
    }
    ids = set()
    for name, reference in expected.items():
        rows = read_table(name)
        ids.update(row["case_id"] for row in rows)
        groups = {row["group"] for row in rows}
        for group in groups:
            subset = [row for row in rows if row["group"] == group]
            require(grouped_mean(subset, "selected") > grouped_mean(subset, "native"),
                    f"Group mean did not improve in {name}/{group}")
        gains = [float(row["selected"]) - float(row["native"]) for row in rows]
        native = grouped_mean(rows, "native")
        selected = grouped_mean(rows, "selected")
        counts = (sum(x > 0 for x in gains), gains.count(0), sum(x < 0 for x in gains))
        observed = (len(rows), len(groups), round(native, 2), round(selected, 2), *counts)
        require(observed == reference, f"Unexpected {name} results {observed}")
        print(f"{name:<12} {len(rows)} pairs, {native:.2f} -> {selected:.2f}, "
              f"{counts[0]} higher / {counts[1]} equal / {counts[2]} lower")
        if name == "paintbench":
            accuracy = tuple(round(grouped_mean(rows, key + "_preservation_accuracy"), 2)
                             for key in ("baseline", "selected"))
            require(accuracy == (67.64, 91.66), "Unexpected preservation accuracy")
    require(len(ids) == 470, "Duplicate case IDs")
    for table in ("revisions", "replay"):
        rows = read_table(table)
        require(len(rows) == 470 and {r["case_id"] for r in rows} == ids, f"Case mismatch in {table}")
    complex_rows = read_table("c3edit")
    for row in complex_rows:
        yes, total = int(row["yes"]), int(row["total"])
        require(0 <= yes <= total and total > 0, f"Invalid checks for {row['id']}")
        require(math.isclose(yes / total, float(row["isr"])) and int(row["sia"]) == (yes == total),
                f"Inconsistent instruction scores for {row['id']}")
    passed = sum(int(row["sia"]) for row in complex_rows)
    isr = 100 * mean(float(row["isr"]) for row in complex_rows)
    require((len(complex_rows), passed, round(isr, 2)) == (54, 36, 92.88), "Unexpected C3-Edit scores")
    print(f"C3-Edit      {passed}/54 pass every instruction check, mean ISR {isr:.2f}%.")


def run_scripts(files: list[Path]) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        for path in files:
            shutil.copyfile(path, work / path.name)
        for name in SCRIPTS:
            subprocess.run([sys.executable, "-E", "-s", "-B", "-X", "utf8", name + ".py"],
                           cwd=work, check=True, stdout=subprocess.DEVNULL)
        tables = sorted(work.glob("ref-*.tex"))
        require(len(tables) == 3 and all(p.stat().st_size for p in tables), "Missing reference tables")
    print("Ran all five analysis scripts and regenerated three comparison tables in temporary storage.")


if __name__ == "__main__":
    try:
        files = check_files()
        check_results()
        run_scripts(files)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Verification failed. {exc}")
