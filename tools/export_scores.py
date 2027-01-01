"""Render the verified public README and Pages aggregates for machines."""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def public_scores(s):
    """Expand the three verified summary records without exposing individual cases."""
    v, p, c = (s[k] for k in ("ve", "pb", "c3"))
    base = "https://github.com/QHY1919810/Unlocking-Precise-Image-Editing/blob/main/analysis/"

    def paired(row, metric, total, groups):
        return {
            "updated_at": row["time"].replace(" ", "T") + ":00+08:00",
            "paired": True,
            "cases": row["n"],
            "pilot_cases_included": row["pilot"],
            "full_benchmark_cases": total,
            "metric": metric,
            "equal_weight_groups": groups,
            "piece": float(row["s"]),
            "native": float(row["b"]),
            "difference_points": float(row["d"]),
        }

    def split(start):
        isr, sia, tap = map(float, c["v"][start : start + 3])
        return {"ISR_percent": isr, "SIA_percent": sia, "TAP_out_of_5": tap}

    return {
        "schema_version": 1,
        "method": "PIECE",
        "frozen_base": "Qwen-Image-Edit-2511",
        "scope": "Rolling subsets. Compare paired rows on matched requests only. "
        "Extra inference is allowed. Full-benchmark tables cover different cases and budgets.",
        "rolling_subsets": {
            "VeriEdit-Bench": dict(
                paired(v, "group_mean_H_out_of_100", 1740, 22),
                wins=v["w"],
                ties=v["t"],
                losses=v["l"],
            ),
            "PaintBench": dict(
                paired(p, "mIoU_percent", 1920, 20),
                diagnostics_excluded=p["diag"],
                editing_accuracy_percent=float(p["edit"]),
                preservation_accuracy_percent=float(p["keep"]),
            ),
            "C3-Edit": {
                "updated_at": c["time"].replace(" ", "T") + ":00+08:00",
                "paired": False,
                "hard": dict(split(3), cases=c["h"], full_split_cases=384),
                "extreme": dict(split(6), cases=c["x"], full_split_cases=285),
                "equal_weight_hard_extreme": split(0),
                "all_scored_case_mean": dict(split(9), cases=c["n"], all_passed=c["passed"]),
            },
        },
        "analysis_snapshot": {
            "date": "2026-12-31",
            "verify": "python verify.py",
            "VeriEdit-Bench": {"pairs": 177, "file": base + "veriedit.csv"},
            "PaintBench": {"pairs": 293, "file": base + "paintbench.csv"},
            "C3-Edit": {"cases": 54, "paired": False, "file": base + "c3edit.csv"},
        },
        "published_full_benchmark_tables": {
            "VeriEdit-Bench": base + "published-ve.csv",
            "PaintBench": base + "published-pb.csv",
            "C3-Edit": base + "published-c3.csv",
        },
    }


def render_scores(s):
    return json.dumps(public_scores(s), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without writing")
    args = parser.parse_args()
    blocks = [
        re.findall(r"<!-- verified-scores-v1 (.+?) -->", (ROOT / p).read_text(encoding="utf-8"))
        for p in ("README.md", "docs/index.html")
    ]
    if len(blocks[0]) != 1 or blocks[0] != blocks[1]:
        raise SystemExit("README and Pages must contain identical verified score records.")
    expected = render_scores(json.loads(blocks[0][0])).encode("utf-8")
    path = ROOT / "docs/scores.json"
    if args.check:
        if expected != path.read_bytes():
            raise SystemExit("Stale scores.json. Run python tools/export_scores.py.")
    else:
        path.write_bytes(expected)
    print("Verified three benchmark summaries.")


if __name__ == "__main__":
    main()
