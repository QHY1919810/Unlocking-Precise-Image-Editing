"""Audit the original selections against a single cold replay. Python 3.10+."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median

def load(name):
    with (Path(__file__).parent / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def summary(benchmark, replay):
    groups = defaultdict(list)
    errors, differences, byte_matches, pixel_matches = [], {}, 0, 0
    for row in load(benchmark):
        case_id = row["case_id"]
        result = replay[case_id]
        assert result["benchmark"] == benchmark
        match = row["selected_sha256"] == result["replay_sha256"]
        assert match == bool(int(row["byte_replay"]))
        byte_matches += match
        pixel_matches += int(result["changed_pixels"]) == 0
        errors.append(float(result["rgb_mae"]))
        x, y = float(row["selected"]), float(result["replay_score"])
        assert not match or abs(x-y) < 1e-5
        groups[row["group"]].append((x, y))
        differences[case_id] = y - x
    def macro(index):
        return mean(mean(pair[index] for pair in rows) for rows in groups.values())
    original, repeated = macro(0), macro(1)
    change = list(map(abs, differences.values()))
    worst = max(differences, key=lambda k: abs(differences[k]))
    return dict(benchmark=benchmark, n=len(errors), byte_matches=byte_matches,
                pixel_matches=pixel_matches, mean_rgb_mae=mean(errors),
                max_rgb_mae=max(errors), original=original, replay=repeated,
                signed_macro_change=repeated-original, mean_abs_change=mean(change),
                median_abs_change=median(change), max_abs_change=max(change),
                over_one=sum(a>1 for a in change), worst_id=worst, worst_shift=differences[worst])

if __name__ == "__main__":
    replay = {row["case_id"]: row for row in load("replay")}
    assert len(replay) == 470
    for b in ("veriedit", "paintbench"):
        for key, value in summary(b, replay).items():
            print(key, value)
