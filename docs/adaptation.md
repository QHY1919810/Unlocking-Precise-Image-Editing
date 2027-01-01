# Edit your own image with PIECE

[PIECE home](../README.md) · [Runtime setup](../inference/README.md#local-backend) · [Recorded cases](../inference/CASES.md)

A custom experiment starts from one PNG and an instruction. Each invocation generates at most one image. A person or an external agent with visual access compares it to the source, records evidence and writes the next revision. No API key is needed by this local driver.

## 1. Check the input offline

Run from the repository root with Python 3.10 or later. Replace the sample file with **your own 1280 × 960 PNG** and change the text. Prepare the image at that resolution before defining coordinates. The driver does no implicit cropping or padding.

```sh
python piece.py edit --image docs/assets/heart-input.png --instruction "Move the yellow heart right by 15.23% of the 960-pixel content width." --criterion "Keep the other shapes in place." --output runs/heart --max-trials 3 --check-only
```

Expect `B000: static checks passed`. The check verifies the PNG header, syntax, GPU layout and static policy flags. Optional backend and weight paths add backend verification and weight size checks. This step skips image decoding and model execution and leaves the output directory uncreated. It cannot predict visual quality or GPU memory use.

## 2. Run the native baseline

Complete the [backend and weights setup](../inference/README.md#local-backend) first. Expose **one** NVIDIA GPU with CUDA compute capability 8.6 and BF16 for the default path. For two compatible visible GPUs use `--gpus 2` at the start. The corresponding frozen native template comes from [chart B000](../inference/benchmarks/chart_0003/B000/program.py) or [C³-Edit B000](../inference/benchmarks/c3_0049/B000/program.py). Only the sampler is reused. Your PNG and instruction supply the conditioning.

```sh
python piece.py edit --image docs/assets/heart-input.png --instruction "Move the yellow heart right by 15.23% of the 960-pixel content width." --criterion "Keep the other shapes in place." --output runs/heart --max-trials 3 --weights weights --diffsynth .backend
```

Choose a new directory. The default budget of three includes B000 and permits up to two more completed trials. `--criterion` is repeatable. The complete instruction is always r1. The driver saves `source.png`, `plan.json` and a `rounds/B000/` directory with the sampled image, effective program, request, runtime report and blank review. Keep experiments private unless you intend to share the inputs and instructions.

## 3. Inspect, revise and repeat

Compare `source.png` with `rounds/B000/image.png`. Read `plan.json` and fill in the adjacent `rounds/B000/review.json` using your own observations.

| Field | Expected content |
| --- | --- |
| `items.r1.status` and each further status | `pass`, `fail` or `uncertain` |
| `items.r1.evidence` and each further evidence field | A local observation or measurement for this criterion |
| `items.r1.zoom` and each further zoom field | A magnified observation when the status is uncertain |
| `preservation` | Changes outside the target and their locations |
| `regression` | What worsened since the previous result, or a note that this is the baseline |
| `critical_error` | JSON boolean `true` or `false` |

For this sample, measure against the 960-pixel unpadded content width. The target is 0.1523 × 960 = 146.208 pixels. Measure horizontal displacement and check for vertical drift, shape changes and background damage. For another source, identify the intended frame of reference before translating percentages into coordinates.

If another trial is useful, start by copying the program and request to a fresh candidate directory.

```sh
python -c "from pathlib import Path; import shutil; d=Path('runs/candidate'); d.mkdir(); shutil.copy('runs/heart/rounds/B000/program.py',d); shutil.copy('runs/heart/rounds/B000/request.json',d)"
```

Revise the conditioning or denoising logic for the observed defect. For example, inspect how the [heart program](../inference/benchmarks/paint_0046/B001/program.py) uses spatial information and derive new regions for your own image. Keep the original source, frozen model, guidance scale 4, device layout, seed 1216 and 28-step schedule. Preserve the `generate(source, j, target, event)` entry point and runtime checks. Write the decoded output directly. Do not paint over the result or feed the reference answer into generation.

**Review the candidate code before running it.** The sampler executes ordinary Python with your permissions. The static policy screen cannot sandbox a program. After checking that the candidate performs no pixel writeback, add `"pixels_off": true` to its request JSON. Leave the archived program and completed rounds unchanged.

```sh
python piece.py revise --output runs/heart --candidate runs/candidate --check-only
python piece.py revise --output runs/heart --candidate runs/candidate --weights weights --diffsynth .backend
```

Inspect the new round and finish its review before continuing. Keep a single writer per experiment. Each revision starts from the original PNG with the same initial noise. Stop once the result meets the requirements, further work has little value, or the budget runs out.

## 4. Select a reviewed image

Use the actual winning round and your evidence in place of the example arguments.

```sh
python piece.py select --output runs/heart --round B000 --reason "Replace with your observed reason for choosing this round."
```

`choice.json` records the relative image path, SHA-256, reason, trial count, critical-error flag and any failed or uncertain criterion IDs. The selection locks this run. Disclose unresolved issues with the chosen image. This local budget and review procedure serves exploratory edits. For the archived benchmark decision rules and strict source replay, use [the original experiment tools](../inference/README.md).
