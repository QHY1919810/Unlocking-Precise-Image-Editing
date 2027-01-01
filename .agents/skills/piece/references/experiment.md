# A guided experiment on a new image

Run from the current PIECE repository. Read `docs/adaptation.md` for the runner contract. Separate the requested changes from everything that must be preserved. Specify testable criteria, measurement units, an output directory and a trial budget. The budget includes the native run. A 1280 × 960 PNG is required. If the image needs padding or resizing, preserve the original and clarify the coordinate system before interpreting displacement.

## Check before generating

```sh
python piece.py edit --image docs/assets/heart-input.png --instruction "Move the yellow heart right by 15.23% of the 960-pixel content width" --criterion "Keep the other shapes fixed" --output runs/heart --max-trials 3 --check-only
```

Replace the example paths and criteria. Check the local backend and hardware as described in [replay.md](replay.md). For a real run replace `--check-only` with `--weights weights --diffsynth .backend`. The first generated trial is B000. No prompt-only command automates the remaining visual decisions.

## Inspect, revise, select

1. Inspect the source and `runs/heart/rounds/B000/image.png` at full view and in aligned crops. Check target geometry, boundaries, nearby objects, text and global consistency. Fill each entry in that round's `review.json` with pass, fail or uncertain and specific evidence. Add a zoom observation for uncertainty. Record preservation, regression and critical errors. Never invent evidence for an unseen image.
2. If a meaningful defect remains and trials are available, search the catalog for a related technique. Explain one hypothesis and what observation would falsify it. Start from the local trial, copying its program and request to a separate candidate directory. Adapt coordinates, affected regions, conditioning or latent updates to this source. Preserve the initial noise, model weights, GPU layout and the evaluation requirements. Inspect both files. Revisions must declare `pixels_off` true, respect the runtime contract and use no output-space retouching. Static checks do not sandbox Python.
3. Test with `python piece.py revise --output runs/heart --candidate runs/candidate --check-only`. To generate, replace the check flag with the same weights and backend options. Compare the new trial against the source and best prior result. Record any regression before another change.
4. Stop once the request is met, no justified revision remains, or the budget is exhausted. Compare valid reviewed trials, including earlier ones. A lower defect count cannot excuse a critical regression. Choose with `python piece.py select --output runs/heart --round B000 --reason "Explain the visible evidence"` using the actual best eligible round and rationale. Selection locks the experiment. If no acceptable round exists, report that outcome and the remaining issues.
