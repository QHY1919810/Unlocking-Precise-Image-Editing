"""Local experiment driver for C3-Edit 1187. Review each image before revising."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run import RUNTIME, paths, select
from trace import CASE, read

sys.path.insert(0, str(RUNTIME))
from review import audit, sha


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def blank_round(output, criteria):
    return {
        "sha256": sha(output),
        "items": {key: {"status": "", "evidence": "", "uncertain": False, "zoom": ""}
                  for key in criteria},
        "preservation": "", "global": "", "regression": "", "critical_error": None,
    }


def run_trial(args):
    root = args.directory
    record = root / "review.json"
    rounds = root / "rounds"
    if (root / "choice.json").exists():
        raise ValueError("This study already has a locked selection.")
    if record.exists():
        state = json.loads(record.read_bytes())
        i = len(list(rounds.glob("B*/sent.json")))
        audit(record, rounds, next_label=f"B{i:03d}")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Use an empty study directory or an existing study.")
        i = 0
        state = {"requirements": {r["id"]: r["original_zh"] for r in read(CASE / "requirements.csv")},
                 "rounds": {}, "selected_round": "", "decision": "", "remaining": [],
                 "stop_reason": ""}
    label = f"B{i:03d}"
    initial = select("c3_0049", "B000")
    original, request, source = paths(initial)
    caps = initial["recorded_cap_mib"]
    if i == 0:
        if args.candidate:
            raise ValueError("Start with the recorded native program. Omit --candidate.")
        program = original
    else:
        if not args.candidate:
            raise ValueError("Supply a reviewed directory with program.py and request.json.")
        program = args.candidate / "program.py"
        request = args.candidate / "request.json"
        if json.loads(request.read_bytes()).get("pixels_off") is not True:
            raise ValueError("Review the program and declare pixels_off before running a revision.")
    if not args.check_only and not (args.weights and args.diffsynth):
        raise ValueError("Supply --weights and --diffsynth for inference.")
    if not args.check_only:
        rounds.mkdir(exist_ok=True, parents=True)
    # A failed local invocation leaves no completed attempt in the study.
    with tempfile.TemporaryDirectory(dir=None if args.check_only else root) as t:
        tmp = Path(t)
        shutil.copyfile(program, tmp / "program.py")
        shutil.copyfile(request, tmp / "request.json")
        target = tmp / "native.png"
        cmd = [sys.executable, str(RUNTIME / "replay.py"), "--program", str(tmp / "program.py"),
               "--request", str(tmp / "request.json"), "--source", str(source),
               "--output", str(target), "--caps-mib", *map(str, args.caps_mib or caps)]
        for name in ("weights", "diffsynth"):
            if getattr(args, name):
                cmd.extend(["--" + name, str(getattr(args, name))])
        if args.check_only:
            subprocess.run([*cmd, "--check-only"], check=True)
            return
        report = json.loads(subprocess.check_output(cmd))
        if report["source_sha256"] != initial["source_sha256"] or report["output_sha256"] != sha(target):
            raise ValueError("Source or output changed during execution.")
        sent = {"case": initial["case"], "label": label, "id": f"local-{label}"}
        write(tmp / "sent.json", sent)
        write(tmp / "receipt.json", dict(sent, state="done", native=sha(target), metrics=report))
        state["rounds"][label] = blank_round(target, state["requirements"])
        draft = tmp / "review.json"
        write(draft, state)
        destination = rounds / label
        if destination.exists():
            raise FileExistsError(destination)
        tmp.rename(destination)
        os.replace(destination / "review.json", record)
        print(f"Inspect {destination / 'native.png'} and complete {label} in {record}.")


def lock(root):
    record = root / "review.json"
    result = audit(record, root / "rounds")
    state = json.loads(record.read_bytes())
    selected = result["selected"]
    write(root / "choice.json", dict(case_id="c3_0049", selected_round=selected,
          selected_sha256=state["rounds"][selected]["sha256"],
          research_rounds=result["attempts_after_native"], stop_reason=state["stop_reason"]))
    print("Locked", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    trial = sub.add_parser("trial")
    trial.add_argument("directory", type=Path)
    trial.add_argument("--candidate", type=Path, help="Trusted revision directory after the first trial")
    trial.add_argument("--weights", type=Path)
    trial.add_argument("--diffsynth", type=Path)
    trial.add_argument("--caps-mib", nargs="+", type=int)
    trial.add_argument("--check-only", action="store_true")
    sub.add_parser("lock").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "lock":
        lock(args.directory)
    else:
        run_trial(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
