# Inference and experiments

[Program index](CASES.md) · [Execution manifest](manifest.json) · [C³-Edit checklist](benchmarks/c3_0049/requirements.csv) · [Project page](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/)

Each of the 64 `program.py` files is a recorded implementation of one denoising trajectory. The 26 cases cover 11 development scenes and 15 benchmark requests. Some programs hard-code geometry, colors or masks for their particular source. Changing the prompt alone does not adapt these programs to arbitrary inputs.

The original experiments involved a coding agent that inspected failures and wrote revisions. The release includes the programs, their effective parameters, a local runner, an example experiment driver and the review rules. An experimenter or an external coding agent still has to inspect images, supply evidence and decide what code to try next. Private sessions, production scheduling infrastructure and model weights are outside the release.

## Start with the recorded results

Run all examples below from the repository root. These four commands need only Python 3.10 or later.

```sh
python inference/run.py check
python inference/trace.py
python inference/trace.py --compare B017 B018
python inference/runtime/review.py --self-test
```

In [C³-Edit 1187](benchmarks/c3_0049/), the reviewer checked 20 requirements on each of 34 valid images. From B017 to B018 the checks for the glass spire and its surroundings both changed from fail to pass. The preservation check stayed unresolved. B018 was selected with 19 passes. B019 tied that count, and B034 had 18 passes. The checker validates recorded judgments and selection rules. Those judgments are separate from the [independent benchmark evaluation](../analysis/c3edit.csv). B021 had no image.

Use `--zh` with `--compare` for the original Chinese criteria. The [status table](benchmarks/c3_0049/reviews.csv) omits free-form review notes. `trace.py` checks it against the program manifest and the previously published [pass counts](../analysis/review_trace.csv).

For a second example, compare [chart B001](benchmarks/chart_0003/B001/program.py) and [B002](benchmarks/chart_0003/B002/program.py). B002 restricts the latent updates in blank regions and changes the loss and iteration count. The number of dark margin pixels [fell from 396 to zero](../analysis/chart_margins.csv). Multiple changes occurred together.

## Replaying a program

```sh
python inference/run.py list
python inference/run.py replay hangar --check-only
python inference/run.py replay cockpit --revision AM014 --check-only
python inference/run.py replay c3_0049 --revision B018 --check-only
```

A check validates source bytes, recorded program and request hashes, syntax, dimensions and the static pixel-policy screen. No GPU computation occurs. Inputs for 25 of the 26 cases already appear in [the gallery assets](../docs/assets/). The remaining case, `chart_0003`, needs `--source PATH` pointing to its original formatted 1280 × 960 PNG. The required digest is in [manifest.json](manifest.json). The individual programs and their outputs are identified by SHA-256. Request hashes refer to the public JSON files, which omit internal routing identifiers and unused administrative fields. Line endings in the recorded programs are significant.

### Local backend

**Check the machine before downloading weights.** The original programs require NVIDIA compute capability **8.6**, BF16 and exactly one or two visible GPUs. The hangar example uses one device. C³-Edit 1187 uses two. The memory caps in the [manifest](manifest.json) describe recorded runs. Actual memory use varies, and CPU offloading also needs host RAM.

```sh
python inference/doctor.py --case hangar
python inference/doctor.py --case c3_0049 --revision B018 --json
python inference/setup_assets.py
```

The [doctor](doctor.py) checks the original input, packages, visible devices, backend and file sizes offline. Missing components appear as issues. Use `--skip-gpu` to avoid importing PyTorch and querying CUDA. Use `--strict` to exit with code 1 on incomplete checks. A passing report cannot guarantee enough memory or byte-identical generation.

Start in a fresh Python 3.11 environment. The following example uses the [PyTorch CUDA 12.6 wheels](https://pytorch.org/get-started/previous-versions/) and the [recorded dependency versions](runtime/requirements.txt). Use a compatible NVIDIA driver.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.0 torchvision==0.22.0
python -m pip install -r inference/runtime/requirements.txt
python inference/setup_assets.py --backend
python inference/doctor.py --case hangar
```

Resolve GPU and backend issues before the next step. The [setup helper](setup_assets.py) shows an offline plan with no arguments. The `--backend` flag downloads only the [DiffSynth 2.0.3 wheel](https://pypi.org/project/diffsynth/2.0.3/), checks its SHA-256, applies the project patch and validates seven modules in `.backend`. The [upstream license](https://github.com/modelscope/DiffSynth-Studio/blob/main/LICENSE) applies.

**Optional 57.72 GB download.** Skip the download if you have the [19 matching assets](runtime/weights.json). The explicit command below reads pinned public revisions of [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511). It requires no token. It checks file sizes and SHA-256, reuses verified files and refuses to replace a mismatched file. Use a filesystem that supports hard links. After an interrupted transfer, rerun the command to retry the incomplete file.

```sh
python inference/setup_assets.py --download-weights
```

**Single-GPU replay.** Set `CUDA_VISIBLE_DEVICES` to a single compatible device in your shell, for example `export CUDA_VISIBLE_DEVICES=0` on Linux. For another weights location, pass that directory to each command with `--weights`. The full preflight reads all weight bytes.

```sh
python inference/doctor.py --case hangar --weights weights --diffsynth .backend --full --strict
python inference/run.py replay hangar --weights weights --diffsynth .backend --output runs/hangar.png
```

The wrapper supplies the recorded memory caps unless overridden by `--caps-mib`. Each run starts from the original source and seed 1216, checks the initial noise, runs 28 updates and decodes the final latent. The runner refuses to overwrite an existing PNG. It reports byte agreement with the archived output. Different devices, libraries and execution conditions can change output bytes.

### Manual preparation

If you already have the wheel, skip the first command. Its expected SHA-256 is `c80941505edcc231916b35145f1031c05ea89cf81d6e8abc5102471ec2307d20`. Use a fresh backend directory.

```sh
python -m pip download --only-binary=:all: --no-deps diffsynth==2.0.3 -d .wheel
python -m zipfile -e .wheel/diffsynth-2.0.3-py3-none-any.whl .wheel/source
python inference/runtime/prepare.py --diffsynth .wheel/source/diffsynth --output .backend
```

Place the separately obtained Qwen model assets under a common directory. [weights.json](runtime/weights.json) lists the exact files, byte counts and hashes.

```text
weights/
  Qwen-Image/text_encoder/
  Qwen-Image/vae/
  Qwen-Image-Edit-2511/transformer/
  Qwen-Image-Edit/processor/
```

```sh
python inference/runtime/prepare.py --diffsynth .backend --check-only --weights weights
```

### Docker reference recipe

The [Dockerfile](../Dockerfile) targets Linux x86-64 with [NVIDIA GPU support in Docker](https://docs.docker.com/engine/containers/gpu/). Build in a clean checkout. The build downloads dependencies and prepares the backend. Model files stay on the host. The commands below assume the verified weights directory from the preceding steps. This recipe still needs validation on a compatible GPU host.

```sh
docker build -t piece-replay .
mkdir -p runs
docker run --rm --network none --gpus device=0 -v "$PWD/weights:/piece/weights:ro" piece-replay python inference/doctor.py --strict
docker run --rm --network none --gpus device=0 -v "$PWD/weights:/piece/weights:ro" -v "$PWD/runs:/piece/runs" piece-replay python inference/run.py replay hangar --weights weights --diffsynth .backend --output runs/hangar-docker.png
```

### Running a new experiment

[study.py](study.py) is a local adapter for a new study of C³-Edit 1187. It starts with the stored native program. It assigns new sequential IDs to completed trials and checks that every earlier image has a review before the next submission. The original experiment's missing attempt B021 is specific to the recorded history.

```sh
python inference/study.py trial runs/market --check-only
python inference/study.py trial runs/market --weights weights --diffsynth .backend
```

Inspect `runs/market/rounds/B000/native.png`. In `runs/market/review.json`, fill each item's status (`通过`, `未通过` or `存疑`), evidence and uncertainty flag. For doubts, add a zoom observation. Record preservation, global coherence, regressions and whether there is a critical error. Review the next program before executing it. One possible next step uses the archived first revision.

```sh
python inference/study.py trial runs/market --candidate inference/benchmarks/c3_0049/B001 --weights weights --diffsynth .backend
```

To test an original revision, supply a directory containing your own `program.py` and `request.json`. The [runtime](runtime/replay.py) calls `generate(source, j, target, event)`. It executes ordinary Python with the privileges of your process. Only run trusted code. The [static policy check](runtime/policy.py) catches some disallowed calls but cannot establish compliance on its own.

For selection, fill `selected_round`, `decision`, `remaining` and `stop_reason` in the review. Include all failed and uncertain criteria. The [decision function](runtime/review.py) validates completion, early stopping evidence and the attempt budget. For instance, stopping for a plateau at attempts 31–50 requires evidence for the last 15 valid revisions. Use `python inference/study.py lock runs/market` to check and record a selection. Subsequent trials in that study are blocked.

### What an edit can change

A program can change conditioning, intermediate activations, predictions and latents while model parameters stay frozen. Some programs encode a resampled view of the original source. Others differentiate a loss measured on decoder previews. Edited decoded pixels cannot be re-encoded into the trajectory, and the final image cannot be retouched. The runtime checks the PNG and copies its bytes without re-encoding.

### Provenance and scope

The recorded programs retain their original source bytes. The loader and validation logic have been adapted to local paths and fresh processes. The local driver replaces the experiment service. The gallery's helicopter program is an illustrative trial from a paused run. The early prototype and archive scenes are outside this code release. The original [analysis snapshot](../analysis/) remains unchanged.
