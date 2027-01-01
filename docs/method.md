# How PIECE adapts a denoising program

PIECE is **Precise Image Editing through a Chain of Experiments**. Each editing request defines a small experimental problem. Qwen-Image-Edit-2511 stays frozen. The editable object is a Python program for a single denoising trajectory.

## What happens in one chain

1. Define what should change and what should remain fixed before inspecting outputs. Run the native editor on the original source.
2. Compare the result to the source globally and at matching local crops. Record evidence per requirement. For uncertain details, inspect at a larger scale.
3. Choose a failure and a testable intervention. Examples include adjusting spatial conditioning, feature transport, denoiser activations, velocity or latent optimization. Inspect a proposed program before executing it.
4. Restart from the original input and identical initial noise. In the recorded protocol a full trial uses seed 1216 and 28 updates. Source resampling is allowed. Edited previews are for inspection only. Keep the final decoder output untouched.
5. Review the trial for both improvement and regression. Stop when satisfied, the budget runs out, or further changes lack justification. Select a reviewed result before independent scoring. The best result may come from an earlier trial.

The external reviewer supplies the visual evidence and next program. The [local runner](adaptation.md) manages files, budget and the recorded choice. Static checks cannot establish visual quality.

## A worked example without a GPU

For C³-Edit 1187, compare [B017](../inference/benchmarks/c3_0049/B017/program.py) and [B018](../inference/benchmarks/c3_0049/B018/program.py).

```sh
python inference/trace.py --compare B017 B018
python inference/trace.py --compare B017 B018 --zh
```

The [review record](../inference/benchmarks/c3_0049/reviews.csv) goes from 17 to 19 of 20 requirements passing. The glass spire and its location improved. Preservation of unrelated content still failed. B018 was selected even though later trials existed. These are the experimenter's checks, separate from independent scoring.

## A measurement with an explicit unit

The [yellow heart](../inference/benchmarks/paint_0046/B001/) moves 15.23% of a 960-pixel content width. The intended shift is 146.208 px. The program rounds the displacement to 146 px. At a yellow mask threshold of 220 (red and green ≥ 220, blue ≤ 35), the [measured horizontal centroid shift](../analysis/geometry.csv) is about 146.000 px. The absolute error of 0.208 px applies to this displacement. The [boundary F1](../analysis/pixels.csv) for this example was 15.15% at one-pixel tolerance and a CIE76 threshold of 5. Other shapes and metrics need separate checks.

## Reading the data

* [cases.json](cases.json) maps bilingual task labels to archived revisions, source files, expected images and GPU counts. A null input requires a separately obtained original. A null reference means no preview is included for that revision. The helicopter is illustrative.
* [scores.json](scores.json) separates rolling subsets, the frozen 31 December analysis and published full-benchmark tables. Each rolling record carries its own timestamp. C³-Edit reports equal-weight Hard and Extreme means as well as case-weighted scores, without a paired native run.
* [Source notes](../analysis/README.md) explain the metrics, samples and attribution. The rolling numbers include additional cases. Running `python verify.py` reproduces the frozen summary.
* [Research history](../analysis/method_history.md) and the [experiment guide](adaptation.md) describe the original development and the reusable local workflow.
