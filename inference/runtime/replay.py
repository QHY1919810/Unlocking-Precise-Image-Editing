"""Replay one trusted, frozen generation program in a fresh Python process.

The program is ordinary Python with full process privileges. Use only reviewed
local programs. --check-only inspects the inputs without executing that code.
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types

from policy import pixels_check
from prepare import digest, model_function, source_files, verify_weights

NOISE = 'c4c16a5d9410c2c97dc443d6ad3761487266c618ada3fb7c799ba89fda96bd76'


def inspect_program(source, code, request):
    """Check the public source format, historical declarations and entry point."""
    policy = pixels_check(code, request)
    j = json.loads(request)
    if not all(isinstance(j[key], str) for key in ('prompt', 'negative_prompt')):
        raise ValueError('Both prompts must be strings.')
    if type(j['cfg_scale']) not in (float, int) or not math.isfinite(j['cfg_scale']):
        raise ValueError('Invalid guidance scale.')
    if not policy['scene'] and j['cfg_scale'] != 4:
        raise ValueError('The benchmark guidance scale is 4.')
    tree = ast.parse(code)
    compile(tree, 'program.py', 'exec')
    fn = next((f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'generate'), None)
    if not fn or len(fn.args.args) != 4:
        raise ValueError('Expected generate(source, j, target, event).')
    # The program binds the source dimensions. The 1280 x 960 output grid
    # is independent of the input size for the illustrative scene programs.
    expected = next((ast.literal_eval(node.test.comparators[0]) for node in fn.body
                     if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
                     and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
                     and ast.unparse(node.test.left) == 'src.size'), None)
    if expected not in ((724, 543), (1280, 960)):
        raise ValueError('Unrecognized program source-size assertion.')
    with source.open('rb') as f:
        header = f.read(24)
    if (len(header) != 24 or header[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            or struct.unpack('>II', header[16:]) != expected):
        raise ValueError(f'Use the original {expected[0]} x {expected[1]} source PNG for this program.')
    dev = next((ast.literal_eval(node.value) for node in fn.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'dev' for t in node.targets)), None)
    if dev not in ([0], [0, 1]):
        raise ValueError('Unrecognized GPU layout.')
    return j, len(dev), policy


def install_engine(directory, checked):
    """Rebuild the small engine namespace using only verified local modules."""
    package = types.ModuleType('engine')
    package.__path__ = []
    sys.modules['engine'] = package
    for name, filename in (
        ('general_modules', 'models/general_modules.py'),
        ('conv', 'utils/state_dict_converters/qwen_image_text_encoder.py'),
        ('qwen_image_dit', 'models/qwen_image_dit.py'),
        ('qwen_image_vae', 'models/qwen_image_vae.py'),
        ('qwen_image_text_encoder', 'models/qwen_image_text_encoder.py'),
        ('flow_match', 'diffusion/flow_match.py'),
        ('model_fn', 'pipelines/qwen_image.py'),
    ):
        module = types.ModuleType('engine.' + name)
        module.__package__ = 'engine'
        module.__file__ = str(directory / filename)
        sys.modules[module.__name__] = module
        setattr(package, name, module)
        code = model_function(checked) if name == 'model_fn' else checked[filename]
        exec(compile(code, module.__file__, 'exec'), module.__dict__)


def run(args, code, j, count, checked):
    # The archived worker used these settings before the first torch import.
    os.environ.update(COE_WEIGHTS=str(args.weights.resolve()), COE_DIFFSYNTH=str(args.diffsynth.resolve()),
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import torch
    from PIL import Image
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != count:
        raise ValueError(f'The program requires exactly {count} visible CUDA device(s).')
    for i in range(count):
        if torch.cuda.get_device_capability(i) != (8, 6):
            raise ValueError('This program requires CUDA compute capability 8.6.')
    caps = args.caps_mib or [torch.cuda.mem_get_info(i)[0] // 1048576 - 1024 for i in range(count)]
    if min(caps) <= 0:
        raise ValueError('Insufficient free device memory.')
    os.environ['SL60_CAP_MIB'] = str(caps[0])
    for i, value in enumerate(caps):
        os.environ['SL60_CAP_' + str(i)] = str(value)
        total = torch.cuda.get_device_properties(i).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.98, value * 1048576 / total), i)
    install_engine(args.diffsynth.resolve(), checked)
    import models_native
    for i in range(count):
        torch.cuda.reset_peak_memory_stats(i)

    def event(stage, **kw):
        print(json.dumps(dict(stage=stage, **kw)), file=sys.stderr, flush=True)

    env = {'__name__': 'round_program', '__file__': str(args.program.resolve())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        target = Path(tmp) / 'image.tmp'
        with torch.random.fork_rng():
            exec(compile(code, env['__file__'], 'exec'), env)
            metrics = env['generate'](args.source.resolve(), j, target, event)
        with Image.open(target) as im:
            if im.size != (1280, 960) or im.mode != 'RGB' or im.format != 'PNG':
                raise ValueError('Unexpected output format.')
            im.load()
        if metrics['steps'] != 28 or metrics['seed'] != 1216 or metrics['noise'] != NOISE:
            raise ValueError('Schedule, seed or initial noise mismatch.')
        raw = target.read_bytes()
        with args.output.open('xb') as f:
            f.write(raw)
    return dict(output_sha256=digest(raw), caps_mib=caps, noise=metrics['noise'],
                steps=metrics['steps'], seed=metrics['seed'], weights=models_native.usage())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'program', 'request'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--output', type=Path, help='New PNG file. Existing files are preserved.')
    p.add_argument('--weights', type=Path, help='Parent of Qwen-Image and Qwen-Image-Edit-2511')
    p.add_argument('--diffsynth', type=Path, help='The prepared backend directory')
    p.add_argument('--caps-mib', type=int, nargs='+', help='One memory cap in MiB per visible GPU')
    p.add_argument('--check-only', action='store_true', help='Check PNG header, syntax, flags and any supplied dependencies without running the program')
    args = p.parse_args()
    if not __debug__:
        p.error('Program assertions require normal Python mode.')
    if not args.check_only:
        if not all((args.weights, args.diffsynth, args.output)):
            p.error('--weights, --diffsynth and --output are required for generation.')
        if args.output.exists():
            p.error('Choose a new output file.')
    code = args.program.read_bytes()
    request = args.request.read_bytes()
    j, count, policy = inspect_program(args.source, code, request)
    if args.caps_mib and (len(args.caps_mib) != count or min(args.caps_mib) <= 0):
        p.error(f'Pass {count} positive memory cap(s).')
    report = dict(program_sha256=digest(code), request_sha256=digest(request),
                  source_sha256=digest(args.source.read_bytes()), gpu_count=count, policy=policy)
    checked = source_files(args.diffsynth) if args.diffsynth else None
    if args.weights:
        report['weight_sizes_verified'] = verify_weights(args.weights)
    if not args.check_only:
        report.update(run(args, code, j, count, checked))
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
