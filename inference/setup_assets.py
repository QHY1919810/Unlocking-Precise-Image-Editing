"""Print an offline plan or explicitly prepare verified PIECE assets."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from runtime.prepare import HERE, source_files

WHEEL = (
    "https://files.pythonhosted.org/packages/29/24/"
    "dc079a63407d096f53fb0510e9c4aa2fa74e96fb1dd8948a1c37651f37fa/"
    "diffsynth-2.0.3-py3-none-any.whl"
)
WHEEL_SHA = "c80941505edcc231916b35145f1031c05ea89cf81d6e8abc5102471ec2307d20"
REVISIONS = {
    "Qwen-Image-Edit-2511": "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
    "Qwen-Image": "75e0b4be04f60ec59a75f475837eced720f823b6",
    "Qwen-Image-Edit": "ac7f9318f633fc4b5778c59367c8128225f1e3de",
}
WEIGHTS = json.loads((HERE / "weights.json").read_bytes())


def model_url(name):
    repo, path = name.split("/", 1)
    return f"https://huggingface.co/Qwen/{repo}/resolve/{REVISIONS[repo]}/{path}"


def verified_copy(source, target, size, expected):
    sha = hashlib.sha256()
    total = 0
    for chunk in iter(lambda: source.read(8 << 20), b""):
        total += len(chunk)
        if total > size:
            raise ValueError("Download exceeds the expected size.")
        sha.update(chunk)
        if target is not None:
            target.write(chunk)
    if total != size or sha.hexdigest() != expected:
        raise ValueError("File size or SHA-256 mismatch.")


def fetch(url, path, size, expected):
    print(f"Checking {path} ({size:,} bytes)", flush=True)
    if path.exists():
        if path.stat().st_size != size:
            raise ValueError(f"Existing file has the wrong size: {path}")
        with path.open("rb") as stream:
            verified_copy(stream, None, size, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < size:
        raise ValueError(f"Insufficient free space for {path}")
    # Keep unverified bytes separate. Publish without replacing a concurrent writer.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "download"
        req = Request(url, headers={"User-Agent": "PIECE-asset-setup/1"})
        with urlopen(req, timeout=120) as response, stage.open("xb") as stream:
            verified_copy(response, stream, size, expected)
        path.hardlink_to(stage)


def backend(output):
    if output.exists():
        source_files(output)
        print(f"Verified existing backend at {output}.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        wheel = Path(tmp) / "diffsynth.whl"
        fetch(WHEEL, wheel, 278048, WHEEL_SHA)
        tree = Path(tmp) / "backend"
        with ZipFile(wheel) as archive:
            for name in json.loads((HERE / "backend_hashes.json").read_bytes()):
                file = tree / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(archive.read("diffsynth/" + name))
        for name, data in source_files(tree, patch=True).items():
            (tree / name).write_bytes(data)
        source_files(tree)
        tree.rename(output)
    print(f"Prepared verified backend at {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        action="store_true",
        help="Fetch the DiffSynth wheel and prepare seven verified modules",
    )
    parser.add_argument(
        "--diffsynth", type=Path, default=Path(".backend"), help="Output backend directory"
    )
    parser.add_argument(
        "--download-weights", action="store_true", help="Fetch and verify Qwen files (57.72 GB)"
    )
    parser.add_argument(
        "--weights", type=Path, default=Path("weights"), help="Root for Qwen assets"
    )
    args = parser.parse_args()
    if not args.backend and not args.download_weights:
        print("Offline plan. No files will be written or downloaded.")
        print(f"Backend: {args.diffsynth} (DiffSynth 2.0.3, 278,048 bytes)")
        print(
            f"Weights: {args.weights} ({len(WEIGHTS)} files, {sum(s for s, _ in WEIGHTS.values()):,} bytes)"
        )
        for name, (size, _) in WEIGHTS.items():
            print(size, model_url(name))
        return
    if args.backend:
        backend(args.diffsynth)
    if args.download_weights:
        for name, (size, expected) in WEIGHTS.items():
            fetch(model_url(name), args.weights / name, size, expected)
        print(f"Verified {len(WEIGHTS)} model files.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
