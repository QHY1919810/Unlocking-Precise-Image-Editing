"""Inspect, check and replay the released programs. Run from any directory."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = HERE / "runtime"
ASSETS = ROOT / "docs" / "assets"
MANIFEST = json.loads((HERE / "manifest.json").read_bytes())
PROGRAMS = MANIFEST["programs"]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verified_file(file, expected):
    require(file.is_file(), f"Missing file: {file}")
    require(digest(file) == expected, f"Different bytes: {file}")
    return file


def select(case, revision=None):
    rows = [r for r in PROGRAMS if r["case"] == case]
    if revision:
        rows = [r for r in rows if r["revision"] == revision]
    else:
        rows = [r for r in rows if r["status"] in ("selected", "illustrative")]
    require(len(rows) == 1, f"Unknown case or revision: {case} {revision or ''}. Use list.")
    return rows[0]


def paths(row, override=None):
    folder = HERE / row["folder"]
    code = verified_file(folder / "program.py", row["program_sha256"])
    request = verified_file(folder / "request.json", row["request_sha256"])
    source = override or (ASSETS / row["input"] if row["input"] else None)
    if source:
        verified_file(source, row["source_sha256"])
    if row["reference"]:
        verified_file(ASSETS / row["reference"], row["output_sha256"])
    return code, request, source


def check():
    sys.path.insert(0, str(RUNTIME))
    from replay import inspect_program
    from policy import pixels_check
    from trace import audit

    missing, seen, all_files = set(), set(), set()
    for row in PROGRAMS:
        folder = row["folder"]
        require(folder not in seen, f"Duplicate: {folder}")
        seen.add(folder)
        code, req, src = paths(row)
        all_files.update([code, req])
        raw = code.read_bytes()
        ast_tree = ast.parse(raw)
        compile(ast_tree, str(code), "exec")
        values = [ast.literal_eval(n.value) for n in ast_tree.body if isinstance(n, ast.Assign)
                  and any(getattr(t, "id", None) == "NOISE" for t in n.targets)]
        require(values == [MANIFEST["noise_sha256"]], f"Unexpected initial noise for {folder}")
        if src:
            _, count, _ = inspect_program(src, raw, req.read_bytes())
            require(count == row["gpus"] == len(row["recorded_cap_mib"]), folder)
        else:
            pixels_check(raw, req.read_bytes())
            json.loads(req.read_bytes())
            missing.add(row["case"])

    on_disk = {p for group in ("scenes", "benchmarks") for p in (HERE / group).glob("*/*/*")
               if p.name in ("request.json", "program.py")}
    require(all_files == on_disk, "Manifest and release files differ")
    cases = {r["case"] for r in PROGRAMS}
    for case in cases:
        select(case)
        require(len({r["source_sha256"] for r in PROGRAMS if r["case"] == case}) == 1,
                f"Input changed in {case}")
    for name in ("paintbench", "veriedit"):
        with (ROOT / "analysis" / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
            for metric in csv.DictReader(stream):
                case = metric["case_id"]
                if case in cases:
                    row = select(case)
                    require((row["revision"], row["output_sha256"]) ==
                            (metric["round"], metric["selected_sha256"]), case)
    with (ROOT / "analysis" / "c3edit.csv").open(encoding="utf-8", newline="") as stream:
        for metric in csv.DictReader(stream):
            case = f"c3_{int(metric['seq']):04d}"
            if case in cases:
                row = select(case)
                require(row["revision"] == metric["selected_round"] and
                        row["input"] == "c3-" + metric["id"] + "-input.png", case)
    audit(PROGRAMS)
    print(f"Checked {len(seen)} programs and requests for {len(cases)} cases.")
    print("External source required for replay:", ", ".join(sorted(missing)) or "none")
    print("All bundled inputs and reference PNGs match. No model was run.")


def replay(args):
    row = select(args.case, args.revision)
    code, req, src = paths(row, args.source)
    require(src is not None, "Supply --source with the original formatted PNG. Required SHA-256: "
            + row["source_sha256"])
    command = [sys.executable, str(RUNTIME / "replay.py"), "--program", str(code),
               "--request", str(req), "--source", str(src)]
    for key in ("weights", "diffsynth", "output"):
        value = getattr(args, key)
        if value:
            command.extend(["--" + key, str(value)])
    if args.check_only:
        command.append("--check-only")
    else:
        require(args.output and args.weights and args.diffsynth,
                "Generation requires --output, --weights and --diffsynth.")
    caps = args.caps_mib or row["recorded_cap_mib"]
    command.extend(["--caps-mib", *map(str, caps)])
    print(f"{row['folder']} | {row['gpus']} GPU(s) | caps in MiB: {caps}", flush=True)
    subprocess.run(command, check=True)
    if not args.check_only:
        print("Recorded output SHA-256:", row["output_sha256"])
        print("New output SHA-256:     ", digest(args.output))
        print("Exact PNG match:", digest(args.output) == row["output_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="Show all revisions with GPU counts")
    sub.add_parser("check", help="Verify the release locally using only the Python standard library")
    run = sub.add_parser("replay", help="Replay one frozen program with its exact source")
    run.add_argument("case")
    run.add_argument("--revision", help="Default: the selected or illustrative revision")
    for key in ("source", "weights", "diffsynth", "output"):
        run.add_argument("--" + key, type=Path)
    run.add_argument("--check-only", action="store_true")
    run.add_argument("--caps-mib", type=int, nargs="+", help="Override the original GPU memory caps")
    args = parser.parse_args()
    if args.action == "check":
        check()
    elif args.action == "list":
        for row in PROGRAMS:
            print(f"{row['case']:15s} {row['revision']:7s} {row['status']:13s} "
                  f"{row['gpus']} GPU(s)  {row['group']}")
    else:
        replay(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
