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

The original programs check for NVIDIA compute capability 8.6, BF16 support and exactly one or two visible GPUs. See the manifest for each trial's device count and original memory caps in MiB. These are observed settings, not guaranteed minimum memory requirements. Use a separate Python environment for the [recorded package versions](runtime/requirements.txt), with CUDA-enabled PyTorch. The reference environment uses CPU offloading and requires enough host memory for the model.

Download the [DiffSynth 2.0.3 wheel](https://pypi.org/project/diffsynth/2.0.3/) and extract it without installing it. Its SHA-256 is `c80941505edcc231916b35145f1031c05ea89cf81d6e8abc5102471ec2307d20`. The preparation script applies the project-specific pipeline edits and checks seven modules against their recorded hashes. The upstream code remains under the [DiffSynth-Studio license](https://github.com/modelscope/DiffSynth-Studio/blob/main/LICENSE).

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
python -m pip install -r inference/runtime/requirements.txt
python inference/runtime/prepare.py --diffsynth .backend --check-only --weights weights
python inference/run.py replay hangar --weights weights --diffsynth .backend --output runs/hangar.png
```

Expose the correct number of CUDA devices before launching each process. For example, the hangar program uses one GPU, and the C³-Edit 1187 selection uses two. The wrapper supplies the recorded memory caps unless overridden by `--caps-mib`. A new run starts from the original source and seed 1216, checks the initial noise, runs 28 updates and decodes the final latent. The runner refuses to overwrite an existing PNG. It reports byte agreement with the archived output. Different devices, libraries and execution conditions can change output bytes.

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
