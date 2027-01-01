"""Inspect the local PIECE replay environment without loading any model weights."""

import argparse
import json
import sys
from importlib import metadata
from pathlib import Path

from run import RUNTIME, paths, select
from runtime.prepare import source_files, verify_weights


def packages():
    differences = {}
    for line in (RUNTIME / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        # A CUDA wheel may carry a local version suffix, e.g. 2.7.0+cu126.
        if not installed or installed.split("+")[0] != expected:
            differences[name] = {"expected": expected, "installed": installed}
    return differences


def devices():
    import torch

    rows = []
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            rows.append(
                {
                    "name": torch.cuda.get_device_name(index),
                    "capability": ".".join(map(str, torch.cuda.get_device_capability(index))),
                    "bf16": torch.cuda.is_bf16_supported(),
                    "free_mib": torch.cuda.mem_get_info(index)[0] // 1048576,
                }
            )
    return rows


def inspect(args):
    row = select(args.case, args.revision)
    issues = []
    if not __debug__:
        issues.append("Replay requires normal Python mode. Remove -O.")
    try:
        if paths(row, args.source)[2] is None:
            issues.append("Supply the original formatted PNG with --source.")
    except (ValueError, OSError) as exc:
        issues.append(str(exc))

    differences = packages()
    if differences:
        issues.append("Check the version differences against inference/runtime/requirements.txt.")
    gpu = None
    if args.skip_gpu:
        issues.append("CUDA checks skipped.")
    else:
        try:
            gpu = devices()
        except (ImportError, RuntimeError, OSError, AssertionError) as exc:
            issues.append(
                f"Could not inspect CUDA ({type(exc).__name__}). Check PyTorch and the NVIDIA driver."
            )
        if gpu is not None:
            if len(gpu) != row["gpus"]:
                issues.append(f"Expose exactly {row['gpus']} CUDA device(s) for this program.")
            for i, device in enumerate(gpu):
                if device["capability"] != "8.6" or not device["bf16"]:
                    issues.append(f"Device {i} needs compute capability 8.6 and BF16 support.")
    try:
        source_files(args.diffsynth)
    except (ValueError, SyntaxError, OSError) as exc:
        issues.append(
            f"Backend unavailable. Check --diffsynth or run setup_assets.py --backend. {exc}"
        )

    manifest = json.loads((RUNTIME / "weights.json").read_bytes())
    wrong = [
        name
        for name, (size, _) in manifest.items()
        if not (args.weights / name).is_file() or (args.weights / name).stat().st_size != size
    ]
    if wrong:
        issues.append(f"{len(wrong)} model assets missing or wrong size. Check --weights.")
    elif args.full:
        try:
            verify_weights(args.weights, full=True)
        except (ValueError, OSError) as exc:
            issues.append(str(exc))
    # models_native expects exact counts when globbing each shard directory.
    folders = {Path(name).parent for name in manifest if name.endswith(".safetensors")}
    for folder in sorted(folders):
        if any(
            (folder / f.name).as_posix() not in manifest
            for f in (args.weights / folder).glob("*.safetensors")
        ):
            issues.append(
                f"Unexpected extra model shards in {folder}. Use a clean weights directory."
            )

    return {
        "case": row["case"],
        "revision": row["revision"],
        "required_gpus": row["gpus"],
        "recorded_cap_mib": row["recorded_cap_mib"],
        "devices": gpu,
        "package_differences": differences,
        "weight_files": len(manifest),
        "weight_bytes": sum(s for s, _ in manifest.values()),
        "weight_check": "size+sha256" if args.full else "size",
        "missing_or_wrong_size": wrong,
        "issues": issues,
        "ready": not issues,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="hangar")
    p.add_argument("--revision")
    p.add_argument("--source", type=Path, help="Original input PNG for a case")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--diffsynth", type=Path, default=Path(".backend"))
    p.add_argument("--full", action="store_true", help="Also hash all weights if all sizes match")
    p.add_argument("--skip-gpu", action="store_true", help="Do not import PyTorch or query CUDA")
    p.add_argument("--strict", action="store_true", help="Exit 1 if preflight is incomplete")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    try:
        report = inspect(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.json:
        print(json.dumps(report))
    else:
        print(
            f"{report['case']}/{report['revision']} requires {report['required_gpus']} GPU(s), "
            f"compute capability 8.6, BF16. Recorded caps in MiB: {report['recorded_cap_mib']}"
        )
        print(
            f"{report['weight_files']} model files, {report['weight_bytes']:,} bytes. "
            f"Check mode: {report['weight_check']}"
        )
        for i, device in enumerate(report["devices"] or []):
            print(f"GPU {i}: {device}")
        for name, version in report["package_differences"].items():
            print(
                f"{name} expected {version['expected']}, found {version['installed'] or 'missing'}"
            )
        for issue in report["issues"]:
            print("-", issue)
        print(
            "Preflight passed."
            if report["ready"]
            else "Preflight incomplete. Use --json for details."
        )
    return int(args.strict and not report["ready"])


if __name__ == "__main__":
    sys.exit(main())
