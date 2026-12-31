# Analysis companion

This archive accompanies *Unlocking Precise Image Editing in Diffusion Models*. The ancillary files contain a fixed snapshot of the experiments and the scripts used to compute the summary statistics. The manuscript includes selected examples. The benchmark image collections, model weights, generation programs and private agent transcripts are excluded.

## Recompute the tables

From the extracted ancillary directory, run `python summarize.py` under Python 3.10 or newer. This step uses only the standard library, reads the CSV files in this directory and prints the paired estimates, leave-one-out ranges, component scores, time accounting, supplementary C³-Edit metrics and strict diagnostics. Read Table 9 in hours by dividing the time totals by 3,600. The printed values retain extra decimals. Rounded column differences can differ from the displayed gains by 0.01.

The inputs are fixed at 31 December 2026, UTC+8. We used the 23:20 VeriEdit, 23:18 PaintBench and 22:04:38 C³-Edit snapshots. The two paired files exclude pilots. Scores for unfinished, unverified and diagnostic items are absent. Pilot-inclusive figures in Section 4 are included separately in pilot-inclusive.csv as descriptive aggregates only. The archive does not enable end-to-end reproduction of the agent search.

## Data dictionary

- veriedit.csv contains 177 non-pilot cases. Native and selected are H on a 0 to 100 scale. The asset identifier links edits of the same source. The group column combines modality and operation, omitting variant suffixes. The first three batches are complete.
- paintbench.csv contains 293 non-pilot main-track pairs. Scores are percentages. The group column is the task, problem_id is the within-task identifier, and row_index is the zero-based row in the frozen test split. The first six batches are complete.
- For both files, round is the selected candidate. B000 is native. Attempts count additional attempts, including ones without a usable output. Byte_replay is one for a byte-identical cold replay. Native_s, extra_s and replay_s sum available run times in seconds, excluding program design and queue time. Extra_timed counts extra attempts with a completed, timed run. A zero sum with zero timed runs provides no evidence of zero compute. A blank replay time is unavailable. The output SHA-256 values identify the frozen PNG files.
- c3edit.csv contains 54 selected-output scores. ISR and SIA are fractions. Empty PSNR and SSIM values are inapplicable. The id column uses the original benchmark identifiers. No paired claims are made for this file.
- pixels.csv contains 293 PaintBench rows on the normalized answer grid. Edit_fraction is a fraction. Diagnostic score columns use percentages. Perfect is 100 for an entirely identical image, otherwise 0. In f5r1, for example, 5 is the CIE76 threshold and 1 is the Chebyshev radius. Empty targets have blank edit and boundary values. Cases paint_0050, paint_0240 and paint_0302 have identical inputs and answers despite belonging to the main track. They retain official scores and preservation diagnostics.
- geometry.csv contains two post hoc measurements on the unpadded native content grid. Each threshold selects yellow pixels by R and G at least t and B at most 255 minus t. The horizontal centroid averages zero-based column indices. The width includes both extreme columns.

## Pixel diagnostics

The optional pixel_metrics.py functions require NumPy. For already aligned uint8 RGB arrays, pass the original input, reference and model output and PaintBench's _rgb_to_lab function to measure(). Return values are fractions before CSV conversion to percentages. The original run used the benchmark resize and center crop with nearest-neighbor sampling after removal of canvas padding. We verified that recomputed threshold-averaged IoUs agreed with all stored PaintBench scores in this subset within 1e-7 on the unit scale. The optional functions require original image access to reproduce the raw measurements.

Sources include https://github.com/flare200020/VeriEdit-Bench , https://huggingface.co/datasets/PaintBench/PaintBench/tree/6cc83e1eb90d43ead6d8cea62705d15603ac7a15 and https://github.com/VisionXLab/C3-Edit/tree/93c392ff3b1c96a303323220c83a032af32c31b8/evaluation . The manuscript gives image credits, metric definitions and limitations.


## External references in Tables 6–8

Run python reference_tables.py to reproduce the numeric rows in the three tables. It reads the three published CSVs alongside the preserved local-case files. It writes ref-ve.tex, ref-pb.tex and ref-c3.tex in this directory. The paper embeds these rows in external.tex with additional section styling. External scores come directly from the benchmark papers, without re-running the models. Each file identifies the source version, table and link.

- published-ve.csv gives cell-weighted and case-weighted H for all 11 systems on the 1,740-case VeriEdit-Bench evaluation, from Wang et al., Table 3. The checkpoint and step settings are in Appendix B.4.
- published-pb.csv gives mIoU in percent for each of four categories and the 20-task main score for all 11 systems in Xu et al., Table 1. Published values have one decimal place. Each category contains five tasks. The local geometric, structural, color and symbolic subsets have 74, 74, 72 and 73 items respectively. We weight the five task means in each category equally. The 96 preservation diagnostics are outside the 1,920-case main track.
- published-c3.csv gives all 21 models from Zhang et al., Tables 2 and 3. ISR and SIA use percentages, TAP uses a 1–5 scale, PSNR uses dB and SSIM is unitless. The source table for TAP, PSNR and SSIM is https://arxiv.org/pdf/2612.16893v1#page=9 . Easy, Medium and the overall columns represent published results only. The local Hard and Extreme subsets contain 30 and 24 scored outputs. The local pooled result is not a four-tier score.

The two types of evidence have different case sets and budgets. Do not use cross-block differences to estimate paired gains or leaderboard positions. The local native runs have the same cases as the selected outputs in VeriEdit and PaintBench. No local native scores are available for C3-Edit.

## Cold replay audit

Run python replay_summary.py in the extracted directory. It uses only standard Python 3.10+ and reads replay.csv alongside veriedit.csv and paintbench.csv. It recomputes the replay table and checks the byte-match indicator against the two SHA-256 columns. Join on case_id. Original selection and prompt search were frozen before this post hoc analysis.

- The replay_sha256 column identifies the single stored cold replay. The two RGB images were compared before benchmark preprocessing at 1280 by 960, including padding. rgb_mae is the arithmetic mean of absolute differences over all pixels and channels in 8-bit intensity units. changed_pixels counts locations with any RGB difference. max_channel_delta is the largest absolute channel difference anywhere in that image.
- replay_score is the H score for VeriEdit-Bench or threshold-averaged IoU in percentage points for PaintBench. Identical PNGs retain the selected score. For differing PNGs we removed canvas padding using the input content box, then resized to the original dimensions with Pillow Lanczos on VeriEdit and ran score.evaluate from the benchmark. On PaintBench we used normalize_output, the benchmark RGB-to-Lab conversion, and the IoU in the paper at thresholds 0 to 10. We checked the selected-image normalization against the stored evaluation images on VeriEdit and the recomputed selected scores against the stored scores on PaintBench.
- The original and replay means and their signed difference give equal weight to the 22 VeriEdit cells or 20 PaintBench tasks. Absolute score changes and RGB discrepancies give each image equal weight. A replay tests one fixed program, with no second search or selection. The image files and benchmark answers are not included.

## Chain of Experiments

Run `python chain_summary.py` with Python 3.10+ to count attempts, valid revisions and changes between successive valid revisions. The script also summarizes stopping decisions, chart margin counts and the self-review trace for item 1187. The CSV files contain per-case summaries. Section 3 also reports checks of the original instruction against the selected prompt, program digests, gradient calls in the selected code and common initial noise. Those checks require the underlying requests, programs and execution logs, which this archive omits. Private transcripts and full visual checklists are also omitted.

- revisions.csv uses the paired sample. States start at B000, with one entry per submitted attempt. Missing means no standard receipt and no candidate image, with a technical hold on file. Two recovered_original entries have preserved images and are included. Program and prompt variant counts exclude the native run. Transitions join consecutive valid revisions, skipping attempts without images. ast_changes counts changes to Python ast.dump(ast.parse(source), include_attributes=False). prompt_changes uses the trimmed prompt string only, ignoring other fields. Both is the intersection. request_changes counts transitions in which the parsed request JSON changed after removing the run ID. It includes parameter changes beyond the prompt. Neither measure proves which operations affected output.
- chart_margins.csv covers VeriEdit chart_0003 on the native 1280 by 960 canvas. The diagnostic counts locations with min(R,G,B) below 230 outside the inclusive rectangle [90,1109] by [132,795] in zero-based coordinates. These figures use the full unscaled images including padding.
- complex_review.csv covers 32 later C3-Edit items, matched by seq and original id. The 22 pilot cases in c3edit.csv are excluded here. The agent applied one list of requirements per case to every valid image. Each image contributes one checklist. The decisions are self-assessments and do not use the independent benchmark scores.
- review_trace.csv contains checklist pass counts for item 1187. Attempt 0 is native. Attempt 21 had no image and is omitted. The selected field identifies the locked image.

## Additional examples and timing

Run python examples.py for the numbers used in Appendices C to E and the two recovered wall times discussed after Table 9. For C3-Edit, example_checks.csv records the agent's own checklist counts. Independent instruction checks and TAP refer only to the committed selection in c3edit.csv. The two lists measure different criteria. All examples are illustrative, selected after the experiments. The 32 later C3-Edit cases use sequence numbers above 24. The score table also includes the 22 scored pilot selections.

example_panels.csv identifies each panel in Figures 7 to 10, including task identifier, stage, and the SHA-256 of the full original 1280 by 960 file before any display processing. Extent specifies the left, top, right and bottom of the displayed region in original canvas pixels, with the last two bounds exclusive. A stage named input refers to the formatted source. All crops and resizing are for display only. C3-Edit inputs come from https://huggingface.co/datasets/VisionXLab/C3-Edit/tree/291d92f3e9a030cd6e4235005441f77ff71dd28a . Original images are subject to the rights of their respective owners.

recovered_time.csv holds two separate wall-time fields for recovered outputs. The standard completion time sum in veriedit.csv excludes these values. Do not add them twice. Neither sum gives GPU hours or total search latency.

example_operations.csv lists each independent instruction judgment for the seven selected C3-Edit images in Figures 7 to 9. Operation names are abbreviated for reference. The index follows the evaluator order. These answers are model judgments on the selected images, distinct from the checklist counts in example_checks.csv.

## Development history

[Method history](method_history.md) describes the author's research decisions, the role of coding agents and the differences between early trials and the evaluated protocol. It contributes no observations to the score tables.
