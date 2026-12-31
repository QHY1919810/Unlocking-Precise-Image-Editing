"""Build the seven-file inference subset from local DiffSynth sources.

The input is the diffsynth/ directory inside the 2.0.3 wheel. No import,
installation or network access is required. The original patch also changed
BasePipeline, which this standalone inference path never loads.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = 'pipelines/qwen_image.py'
ORIGINAL = '988f6248a2321710436f5d147f8833f820c7148e89b8ec6318a34be32e136252'
MODEL_FN = '0156b7e60eeb32f0af6eb8cfdd96ac8a249a0084ef1eadd963fba150e4226b4b'
# Exact local inference shim. The function body comes from the verified pipeline.
HEADER = b"""from __future__ import annotations
import torch,math
from math import prod
from einops import rearrange
def gradient_checkpoint_forward(block,a,b,**kw):return block(**kw)
"""


def digest(b):
    return hashlib.sha256(b).hexdigest()


def source_files(folder, patch=False):
    expected = json.loads((HERE / 'backend_hashes.json').read_bytes())
    checked = {}
    for name, wanted in expected.items():
        raw = (folder / name).read_bytes()
        if patch:
            raw = raw.replace(b'\r\n', b'\n')
            if name == PIPELINE and digest(raw) == ORIGINAL:
                lines = raw.splitlines(keepends=True)
                # Half-open line ranges in the unmodified file, indexed from zero.
                edits = json.loads((HERE / 'pipeline_edits.json').read_bytes())
                for start, end, text in reversed(edits):
                    lines[start:end] = [text.encode('utf-8')]
                raw = b''.join(lines)
        if digest(raw) != wanted:
            raise ValueError(f'{name} differs from the pinned backend. Check the source version and run prepare.py.')
        compile(raw, name, 'exec')
        checked[name] = raw
    model_function(checked)
    return checked


def model_function(checked):
    raw = checked[PIPELINE]
    body = raw[raw.index(b'def model_fn_qwen_image('):]
    code = HEADER + body
    if digest(code) != MODEL_FN:
        raise ValueError('The extracted model function differs from the original engine.')
    compile(code, 'engine/model_fn.py', 'exec')
    return code


def verify_weights(folder, full=False):
    manifest = json.loads((HERE / 'weights.json').read_bytes())
    for name, (size, expected) in manifest.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f'Missing model asset or incorrect size: {name}')
        if full:
            sha = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(8388608), b''):
                    sha.update(chunk)
            if sha.hexdigest() != expected:
                raise ValueError(f'Model asset hash mismatch: {name}')
    return len(manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diffsynth', required=True, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path, help='New directory for the verified backend')
    mode.add_argument('--check-only', action='store_true', help='Verify the patch and generated function in memory')
    p.add_argument('--weights', type=Path, help='Also verify model file sizes and SHA-256 digests')
    args = p.parse_args()
    checked = source_files(args.diffsynth, patch=True)
    print(f'Validated {len(checked)} backend files and the extracted model function.')
    if args.weights:
        print(f'Verified {verify_weights(args.weights, full=True)} model assets.')
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, raw in checked.items():
            path = args.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        print('Prepared local backend. Pass the output directory to replay.py --diffsynth.')


if __name__ == '__main__':
    main()
