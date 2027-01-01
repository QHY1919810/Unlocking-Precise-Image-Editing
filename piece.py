"""Run a local PIECE experiment on a new 1280 x 960 PNG, one reviewed trial at a time."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from inference.run import HERE, RUNTIME, digest, require, select, verified_file


def read(path):
    data = json.loads(path.read_bytes())
    require(isinstance(data, dict), f"Expected a JSON object in {path}.")
    return data


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def blank_review(criteria):
    return {
        "items": {key: {"status": "", "evidence": "", "zoom": ""} for key in criteria},
        "preservation": "",
        "regression": "",
        "critical_error": None,
    }


def validate_review(folder, criteria):
    review = read(folder / "review.json")
    label = folder.name
    require(
        isinstance(review.get("items"), dict) and review["items"].keys() == criteria.keys(),
        f"{label}: review each original criterion.",
    )
    remaining = []
    for key, row in review["items"].items():
        require(
            isinstance(row, dict)
            and row.get("status") in ("pass", "fail", "uncertain")
            and has_text(row.get("evidence")),
            f"{label}: record status and evidence for {key}.",
        )
        if row["status"] == "uncertain":
            require(has_text(row.get("zoom")), f"{label}: add a zoom observation for {key}.")
        if row["status"] != "pass":
            remaining.append(key)
    require(
        all(has_text(review.get(k)) for k in ("preservation", "regression"))
        and type(review.get("critical_error")) is bool,
        f"{label}: fill preservation, regression and critical_error.",
    )
    return {"remaining": remaining, "critical_error": review["critical_error"]}


def audit(root):
    require(not (root / "choice.json").exists(), "Selection already locked.")
    plan = read(root / "plan.json")
    verified_file(root / "source.png", plan["source_sha256"])
    rounds = sorted((root / "rounds").glob("B*"))
    require(0 < len(rounds) <= plan["max_trials"], "Invalid trial count.")
    records = {}
    for number, folder in enumerate(rounds):
        require(folder.name == f"B{number:03d}", "Round history is incomplete.")
        report = read(folder / "report.json")
        require(report["plan_sha256"] == digest(root / "plan.json"), "Experiment plan changed.")
        for file, key in (
            ("image.png", "output"),
            ("program.py", "program"),
            ("request.json", "request"),
        ):
            verified_file(folder / file, report[key + "_sha256"])
        records[folder.name] = validate_review(folder, plan["criteria"])
    return plan, records


def replay(args, source, folder, plan):
    command = [
        sys.executable,
        "-B",
        str(RUNTIME / "replay.py"),
        "--source",
        str(source.resolve()),
        "--program",
        str(folder / "program.py"),
        "--request",
        str(folder / "request.json"),
        "--output",
        str(folder / "image.png"),
    ]
    if args.caps_mib:
        command.extend(["--caps-mib", *map(str, args.caps_mib)])
    for key in ("weights", "diffsynth"):
        if getattr(args, key):
            command.extend(["--" + key, str(getattr(args, key).resolve())])
    # Perform the same static checks for both modes before starting a GPU job.
    check = subprocess.run([*command, "--check-only"], capture_output=True, check=False)
    if check.returncode:
        detail = check.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError(detail[-1] if detail else "Preflight failed.")
    report = json.loads(check.stdout)
    require(report["gpu_count"] == plan["gpus"], "Use the same GPU layout as B000.")
    require(report["source_sha256"] == plan["source_sha256"], "Source changed.")
    if args.check_only:
        return report
    result = json.loads(subprocess.check_output(command))
    for key in ("source_sha256", "request_sha256", "program_sha256", "gpu_count"):
        require(result[key] == report[key], f"Changed after preflight: {key}")
    return result


def trial(args):
    root = args.output
    first = args.action == "edit"
    if first:
        require(
            not root.exists(), "Use a new --output directory, or use revise with an existing run."
        )
        require(1 <= args.max_trials <= 101, "Use 1 to 101 trials including B000.")
        tasks = [args.instruction, *args.criterion]
        require(all(map(has_text, tasks)), "Use a nonempty instruction and criteria.")
        source = args.image
        plan = {
            "source_sha256": digest(source),
            "max_trials": args.max_trials,
            "gpus": args.gpus,
            "criteria": {f"r{i}": t for i, t in enumerate(tasks, start=1)},
        }
        # Both native programs use only the supplied image and request, with the same noise.
        row = select("chart_0003" if args.gpus == 1 else "c3_0049", "B000")
        code = verified_file(HERE / row["folder"] / "program.py", row["program_sha256"])
        request = {"prompt": args.instruction, "negative_prompt": "", "cfg_scale": 4}
        label = "B000"
    else:
        plan, records = audit(root)
        require(
            len(records) < plan["max_trials"], "Trial budget exhausted. Select a reviewed round."
        )
        label = f"B{len(records):03d}"
        source = root / "source.png"
        code = args.candidate / "program.py"
        request = read(args.candidate / "request.json")
        require(
            request.get("pixels_off") is True, "Review the revision and set pixels_off to true."
        )
        require(request.get("cfg_scale") == 4, "Keep cfg_scale at 4.")
    if not args.check_only:
        require(
            args.weights and args.diffsynth, "Supply --weights and --diffsynth or use --check-only."
        )
    dest = root if first else root / "rounds" / label
    if not args.check_only:
        dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=None if args.check_only else dest.parent) as tmp:
        staged = Path(tmp) / "trial"
        folder = staged / "rounds" / label if first else staged
        folder.mkdir(parents=True)
        if first:
            write(staged / "plan.json", plan)
            (staged / "source.png").write_bytes(source.read_bytes())
            source = verified_file(staged / "source.png", plan["source_sha256"])
        (folder / "program.py").write_bytes(code.read_bytes())
        write(folder / "request.json", request)
        report = replay(args, source, folder, plan)
        if args.check_only:
            print(
                f"{label}: static checks passed. Generation uses {plan['gpus']} GPU(s). "
                "No model ran and no experiment was saved."
            )
            return
        verified_file(folder / "image.png", report["output_sha256"])
        report["plan_sha256"] = digest((staged if first else root) / "plan.json")
        write(folder / "report.json", report)
        write(folder / "review.json", blank_review(plan["criteria"]))
        require(
            not dest.exists() and not (root / "choice.json").exists(), "Experiment state changed."
        )
        staged.rename(dest)
    print(f"Inspect {root / 'rounds' / label / 'image.png'} and complete the adjacent review.json.")


def choose(args):
    root = args.output
    plan, records = audit(root)
    require(
        args.round in records and has_text(args.reason), "Choose a reviewed round with a reason."
    )
    image = Path("rounds") / args.round / "image.png"
    choice = dict(
        selected_round=args.round,
        image=image.as_posix(),
        sha256=digest(root / image),
        reason=args.reason,
        trials=len(records),
        max_trials=plan["max_trials"],
        **records[args.round],
    )
    write(root / "choice.json", choice)
    print(json.dumps(choice))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    edit = sub.add_parser("edit", help="Start with native Qwen on your own 1280 x 960 PNG")
    edit.add_argument("--image", required=True, type=Path)
    edit.add_argument("--instruction", required=True)
    edit.add_argument(
        "--criterion", action="append", default=[], help="Extra visual requirement, repeatable"
    )
    edit.add_argument(
        "--max-trials", type=int, default=3, help="Total budget including B000, default 3"
    )
    edit.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    revise = sub.add_parser(
        "revise", help="Test one trusted program after reviewing every prior trial"
    )
    revise.add_argument(
        "--candidate",
        required=True,
        type=Path,
        help="Directory with reviewed program.py and request.json. Runs with your privileges.",
    )
    lock = sub.add_parser("select", help="Lock one reviewed result and record remaining issues")
    lock.add_argument("--round", required=True, metavar="Bnnn")
    lock.add_argument("--reason", required=True)
    for action in (edit, revise, lock):
        action.add_argument("--output", type=Path, required=True, help="Experiment directory")
    for action in (edit, revise):
        action.add_argument("--weights", type=Path)
        action.add_argument("--diffsynth", type=Path)
        action.add_argument("--caps-mib", type=int, nargs="+")
        action.add_argument(
            "--check-only", action="store_true", help="Static checks only, no saved trial"
        )
    args = parser.parse_args()
    if args.action == "select":
        choose(args)
    else:
        trial(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
