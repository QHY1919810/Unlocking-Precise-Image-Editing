# Archived experiments

From the repository root, Python 3.10+ is enough for these checks.

```sh
python inference/run.py check
python inference/trace.py --compare B017 B018
python inference/run.py replay paint_0046 --revision B001 --check-only
python verify.py
```

The trace concerns C³-Edit 1187 (`c3_0049`). The glass spire and its surroundings pass in B018 after failing in B017. Check r20 separately. This self-review differs from independent benchmark scoring. Use `--zh` for the original criteria. The review table contains no B021 image.

The catalog lists one default and any other archived revisions per case. Use the specific revision requested, even if an example shows a different default. The helicopter result is illustrative. For `chart_0003`, obtain the exact original formatted PNG with the expected digest and provide `--source PATH`. Other cases have a bundled input. A missing reference means there is no included preview for that revision.

For generation check `python inference/doctor.py --case hangar --json`, the manifest, and `inference/README.md`. The historical backend checks the exact number of NVIDIA devices, compute capability 8.6 and BF16. Recorded memory caps do not establish a minimum. The model assets total about 57.7 GB. `python inference/setup_assets.py` prints a plan. Download only when appropriate for the user's request and available storage. After the environment, weights and backend are ready, a single-GPU example is

```sh
python inference/run.py replay hangar --weights weights --diffsynth .backend --output runs/hangar.png
```

Use a fresh output path. Report exact PNG agreement separately from visual similarity. Archived programs run as ordinary Python. Review code before execution.

## Evidence

* The finder links to the recorded request, program, source and available reference. Its GPU filter applies to the default revision. For an exact runtime budget read `inference/manifest.json`.
* `analysis/geometry.csv` includes the heart example. At threshold 220 on the 960-pixel-wide content area of the padded 1280 × 960 input, the requested shift was 146.208 pixels and the measured shift was approximately 146.000 pixels. The estimate depends on the threshold. The 0.208-pixel error is specific to centroid displacement. Do not infer universal subpixel boundary accuracy.
* `python verify.py` checks a frozen analysis snapshot. Read `docs/scores.json` for rolling subsets and dated sample sizes. Compare native and selected results on the same requests. The published full-benchmark tables have different populations. C³-Edit has no paired native score in this release.
