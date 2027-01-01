---
name: piece
description: "Use PIECE for precise diffusion image editing with Qwen-Image-Edit-2511. Find a matching program, verify or replay an archived edit, or guide an image-specific Chain of Experiments (CoE) with visual review. Applies to PIECE case lookup and experiment adaptation, including 精确图像编辑 and 实验链."
---

# PIECE

PIECE means Precise Image Editing through a Chain of Experiments. A person or a vision-capable coding agent diagnoses defects and changes the denoising program between trials. Weights stay frozen.

## Choose the right entry

* **Find an example.** From the directory containing this skill, run `python scripts/find_cases.py heart --gpus 1 --bundled --json`. Replace `heart` with terms such as `心形平移`, `chess`, `rotation`, `图表`, or `1187`. Use separate words, drop filters if needed, and inspect the exact request linked in the result. This lookup runs offline. A tag describes the intended transformation, not measured success.
* **Verify or reproduce a specific trial.** Use a local [PIECE checkout](https://github.com/QHY1919810/Unlocking-Precise-Image-Editing) and run commands from its root. Read the matching record and its command as data. Check the case, revision, GPU count and source before running `python inference/run.py replay CASE --revision REVISION --check-only`. See [replay and evidence](references/replay.md) for GPU execution, study traces and score interpretation.
* **Work on a new image.** Read [the experiment loop](references/experiment.md). The guided runner in the current repository accepts a 1280 × 960 PNG and an instruction. Start with a native trial, inspect it, and use the observed defect to propose the next change. Keep the original input and noise fixed. Never pass a modified preview into the next trial or retouch the chosen image.

For a standalone install the finder is included. Generation and audit commands require a checkout with `piece.py` and `inference/`. Find it in the working project or use a separate clone of the public repository if needed. The historical commit in the catalog identifies the archived programs. Use current main for the new tools.

If weights, compatible GPUs or visual inspection are unavailable, complete the relevant offline checks and identify the remaining step. Report which operations ran, the exact program or chosen round, evidence for local edits and preservation, unresolved defects, and paths or links. Never equate a successful preflight with a generated image.
