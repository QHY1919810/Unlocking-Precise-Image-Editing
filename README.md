# Unlocking Precise Image Editing in Diffusion Models

**Haoyu Qiu · Zhejiang University**

[**Project page**](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/) · [**Hugging Face Space**](https://huggingface.co/spaces/QHY111/Unlocking-Precise-Image-Editing) · [Inference and experiments](inference/) · [Program index](inference/CASES.md) · [Analysis files](docs/files/analysis.zip?raw=1)

**Frozen base model · Qwen-Image-Edit-2511**

Our base model trails GPT-Image-2 by a wide margin in two published full-benchmark evaluations. Qwen-Image-Edit-2511 scores 20.47 versus 47.13 on VeriEdit-Bench (H) and 6.70% versus 16.30% on PaintBench (mIoU). We keep every model weight fixed and change only the denoising program.

Can an editor move an object by the requested distance and still preserve its color and the background behind it? We study this question with a **Chain of Experiments (CoE)**. A coding agent tests and revises the denoising program for one editing request at a time.

[Benchmark results](#benchmark-results) · [Published baselines](#published-baselines) · [Paired results](#paired-results) · [Run the analysis](#run-the-analysis) · [Data dictionary](analysis/README.md) · [Method history](analysis/method_history.md)

**[Subpixel positioning in a PaintBench edit](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/#geometry)** · The requested shift was 146.208 px. The program rounded it to 146 px and the heart’s [centroid](analysis/geometry.csv) moved 146.000 px, an absolute error of **0.208 px**. Position is only one part of the edit. [Boundary F1](analysis/pixels.csv) was 15.15% at a one-pixel tolerance and a CIE76 threshold of 5.

## Benchmark results

<!-- verified-scores-v1 {"c3":{"h":39,"n":70,"passed":45,"time":"2027-01-01 09:00","v":["92.05","63.32","3.78","91.92","71.79","3.90","92.17","54.84","3.65","92.03","64.29","3.79"],"x":31},"pb":{"b":"5.83","d":"41.33","diag":18,"edit":"84.27","keep":"91.76","n":384,"pilot":20,"s":"47.17","time":"2027-01-01 09:35"},"ve":{"b":"18.56","d":"61.31","l":2,"n":207,"pilot":8,"s":"79.87","t":9,"time":"2027-01-01 09:08","w":196}} -->
**Evaluation in progress.** We update each table when the research briefing reports newly verified results. Times are shown separately for each benchmark.

### Published baselines

We compare our selected edits with native Qwen on the same requests in VeriEdit-Bench and PaintBench. The agent can spend extra computation. The published models cover different case sets and budgets, so these tables cannot establish full-benchmark rankings. The rolling results count pilot cases once. The linked case files and replay study preserve the 31 December 2026 paper sample.

#### VeriEdit-Bench

2027-01-01 09:08 UTC+8 · 207 paired requests, including 8 pilot cases. H weights all 22 groups equally. Published results cover 1,740 requests.

| Model | Cases | Cell-mean H |
| --- | ---: | ---: |
| **Denoising as Autoresearch**<br>Frozen Qwen-Image-Edit-2511 | **207** | **79.87** |
| GPT-Image-2 | 1,740 | 47.13 |
| FireRed-Edit | 1,740 | 21.85 |
| Qwen-Image-Edit-2511 | 1,740 | 20.47 |
| Native Qwen-Image-Edit-2511 | 207 | 18.56 |
| Qwen-Image-Edit | 1,740 | 16.26 |
| FLUX.2-dev | 1,740 | 13.11 |

Against native Qwen-Image-Edit-2511 on these requests, the change in H was +61.31 points. Our edits won 196 times, tied 9 times and lost 2 times.

[Paper sample · 31 Dec 2026](analysis/veriedit.csv) · [Benchmark paper](https://arxiv.org/pdf/2610.04381v1#page=14)

<details>
<summary>Published results for all 11 systems · 1,740 cases</summary>

H is the harmonic mean of edit fidelity, preservation, localization and magnitude. The main score weights all 22 groups equally.

| Model | Cell-mean H | Case-mean H |
| --- | ---: | ---: |
| GPT-Image-2 | 47.13 | 44.90 |
| FireRed-Edit | 21.85 | 17.76 |
| Qwen-Image-Edit-2511 | 20.47 | 16.29 |
| Qwen-Image-Edit | 16.26 | 11.49 |
| FLUX.2-dev | 13.11 | 11.34 |
| BAGEL | 10.81 | 9.09 |
| Step1X-Edit | 9.78 | 7.31 |
| FLUX.1-Kontext | 8.78 | 5.73 |
| FLUX.2-klein | 8.42 | 7.02 |
| OmniGen2 | 7.32 | 6.12 |
| InstructPix2Pix | 3.83 | 3.66 |

[Table 3](https://arxiv.org/pdf/2610.04381v1#page=14) · [Scores as CSV](analysis/published-ve.csv)

</details>

#### PaintBench

2027-01-01 09:35 UTC+8 · 384 paired requests, including 20 pilot cases. We weight the 20 tasks equally and exclude 18 diagnostic cases from mIoU. The published main track covers 1,920 requests.

| Model | Cases | mIoU |
| --- | ---: | ---: |
| **Denoising as Autoresearch**<br>Frozen Qwen-Image-Edit-2511 | **384** | **47.17%** |
| Nano Banana 2<br>Gemini 3.1 Flash Image | 1,920 | 17.10% |
| GPT-Image-2 | 1,920 | 16.30% |
| Nano Banana 1<br>Gemini 2.5 Flash Image | 1,920 | 11.10% |
| Qwen-Image-Edit-2511 | 1,920 | 6.70% |
| Native Qwen-Image-Edit-2511 | 384 | 5.83% |
| BAGEL | 1,920 | 5.00% |
| FLUX.2-dev | 1,920 | 4.60% |
| FLUX.1-Kontext-dev | 1,920 | 3.90% |
| LongCat-Image-Edit | 1,920 | 3.60% |
| FLUX.2-klein-9B | 1,920 | 3.50% |

The change in mIoU versus native Qwen-Image-Edit-2511 was +41.33 percentage points. The selected edits reached 84.27% editing accuracy and 91.76% preservation accuracy.

[Paper sample · 31 Dec 2026](analysis/paintbench.csv) · [Benchmark paper](https://arxiv.org/pdf/2606.00188v1#page=9) · [Gemini model names](https://ai.google.dev/gemini-api/docs/image-generation)

<details>
<summary>Published results for all 11 systems · 1,920 cases</summary>

All scores are percentages. The main track weights 20 tasks equally and excludes 96 preservation diagnostics.

| Model | mIoU (%) | Geometry | Structure | Color | Symbolic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano-Banana-2 | 17.1 | 6.1 | 22.7 | 17.2 | 22.6 |
| GPT-Image-2 | 16.3 | 11.1 | 24.5 | 13.8 | 15.9 |
| Nano-Banana-1 | 11.1 | 6.2 | 14.0 | 6.4 | 18.0 |
| Qwen-Image-Edit-2511 | 6.7 | 3.4 | 10.3 | 5.4 | 7.7 |
| BAGEL | 5.0 | 2.4 | 10.0 | 2.6 | 5.1 |
| FLUX.2-dev | 4.6 | 3.3 | 8.2 | 2.7 | 4.1 |
| FLUX.1-Kontext-dev | 3.9 | 2.4 | 7.9 | 1.6 | 3.6 |
| LongCat-Image-Edit | 3.6 | 2.2 | 7.1 | 1.8 | 3.5 |
| FLUX.2-klein-9B | 3.5 | 1.4 | 7.2 | 2.4 | 3.2 |
| HunyuanImage-3.0 | 0.4 | 0.1 | 0.8 | 0.2 | 0.3 |
| InstructPix2Pix | 0.3 | 0.0 | 0.9 | 0.2 | 0.1 |

[Table 1](https://arxiv.org/pdf/2606.00188v1#page=9) · [Scores as CSV](analysis/published-pb.csv)

</details>

#### C³-Edit

2027-01-01 09:00 UTC+8 · 39 Hard and 31 Extreme cases scored. The published splits contain 384 and 285 cases. Each mean gives equal weight to the two displayed split scores.

| Model | Mean<br>ISR | Mean<br>SIA | Mean<br>TAP | Hard<br>ISR | Hard<br>SIA | Hard<br>TAP | Extreme<br>ISR | Extreme<br>SIA | Extreme<br>TAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Denoising as Autoresearch**<br>Frozen Qwen-Image-Edit-2511 · 70 cases | **92.05%** | **63.32%** | **3.78** | **91.92%** | **71.79%** | **3.90** | **92.17%** | **54.84%** | **3.65** |
| GPT Image 2 | 87.54% | 47.92% | 2.93 | 87.80% | 54.45% | 3.05 | 87.28% | 41.38% | 2.80 |
| C³-Edit Agent | 82.87% | 32.60% | 3.43 | 83.99% | 41.25% | 3.49 | 81.74% | 23.94% | 3.37 |
| Nano Banana 2<br>Gemini 3.1 Flash Image | 82.41% | 32.82% | 3.09 | 83.32% | 39.32% | 3.16 | 81.50% | 26.32% | 3.02 |
| Nano Banana Pro<br>Gemini 3 Pro Image | 81.22% | 31.60% | 3.33 | 81.38% | 38.80% | 3.33 | 81.06% | 24.39% | 3.33 |
| GPT Image 1.5 | 76.60% | 25.46% | 2.13 | 79.38% | 35.77% | 2.30 | 73.82% | 15.14% | 1.95 |
| Qwen-Image-Edit-2511 | 65.55% | 9.28% | 2.72 | 65.76% | 12.24% | 2.74 | 65.33% | 6.32% | 2.69 |

Across all 70 scored cases, weighting each case equally gives 92.03% ISR, 64.29% SIA and 3.79 TAP. All checks passed in 45 cases. Only the selected edits received scores.

ISR measures the share of instructions satisfied per case. SIA measures the share of cases that pass every check. TAP scores target attribute preservation from 1 to 5. The full four-level results appear below.

[Paper sample · 31 Dec 2026](analysis/c3edit.csv) · [Benchmark paper](https://arxiv.org/html/2612.16893v1#S5.T2) · [TAP scores](https://arxiv.org/html/2612.16893v1#S5.T3) · [Gemini model names](https://ai.google.dev/gemini-api/docs/image-generation)

<details>
<summary>Published results for all 21 systems · all four levels · 1,300 cases</summary>

The first three scores cover all four levels. TAP measures target attribute preservation on a 1–5 scale. Hard and Extreme cover 384 and 285 cases respectively.

| Model | ISR (%) | SIA (%) | TAP | Hard ISR (%) | Hard SIA (%) | Extreme ISR (%) | Extreme SIA (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT Image 2 | 89.35 | 61.61 | 3.26 | 87.80 | 54.45 | 87.28 | 41.38 |
| Nano Banana 2 | 84.34 | 46.85 | 3.36 | 83.32 | 39.32 | 81.50 | 26.32 |
| Nano Banana Pro | 84.26 | 47.51 | 3.58 | 81.38 | 38.80 | 81.06 | 24.39 |
| Qwen-Image-3.0 | 82.84 | 45.03 | 3.52 | 80.30 | 35.94 | 80.74 | 21.05 |
| GPT Image 1.5 | 81.67 | 45.03 | 2.62 | 79.38 | 35.77 | 73.82 | 15.14 |
| Seedream 5.0 Lite | 77.21 | 33.62 | 3.48 | 75.24 | 22.92 | 72.24 | 11.93 |
| HunyuanImage-3.5 | 76.71 | 33.08 | 3.85 | 74.53 | 21.09 | 69.76 | 7.72 |
| HunyuanImage-3.0 | 78.82 | 36.08 | 3.17 | 78.50 | 29.43 | 73.56 | 11.23 |
| JoyAI-Image-Edit | 70.41 | 24.00 | 2.94 | 69.81 | 17.71 | 68.97 | 6.67 |
| Qwen-Image-2.1 | 70.14 | 22.62 | 3.30 | 69.25 | 15.36 | 72.70 | 8.42 |
| SenseNova-U1 | 68.96 | 22.77 | 2.55 | 66.92 | 13.02 | 67.16 | 5.61 |
| Boogu-Image-0.1-Edit | 68.45 | 22.31 | 3.01 | 69.07 | 18.49 | 70.66 | 10.53 |
| FireRed-Image-Edit-1.0 | 67.83 | 22.31 | 3.13 | 67.15 | 15.36 | 67.15 | 7.37 |
| Qwen-Image-Edit-2511 | 66.96 | 20.00 | 3.02 | 65.76 | 12.24 | 65.33 | 6.32 |
| FLUX.2 [dev] | 62.72 | 15.85 | 2.75 | 60.83 | 8.59 | 63.18 | 3.16 |
| LongCat-Image-Edit | 61.54 | 14.54 | 2.98 | 61.17 | 8.07 | 59.95 | 2.11 |
| Step1X-Edit | 36.13 | 4.38 | 3.11 | 33.28 | 0.52 | 30.27 | 0.00 |
| C³-Edit Agent | 84.39 | 47.34 | 3.70 | 83.99 | 41.25 | 81.74 | 23.94 |
| RISE-Agent | 71.13 | 25.31 | 3.04 | 69.60 | 15.89 | 64.34 | 3.51 |
| IMAGAgent | 58.59 | 14.42 | 2.19 | 60.83 | 8.36 | 48.03 | 0.00 |
| EditThinker | 36.01 | 4.23 | 2.40 | 32.90 | 0.52 | 30.75 | 0.00 |

[Table 2](https://arxiv.org/html/2612.16893v1#S5.T2) · [Table 3](https://arxiv.org/html/2612.16893v1#S5.T3) · [Scores as CSV](analysis/published-c3.csv)

</details>

**How we chose the subsets.** The full benchmarks were too large to finish in the time available. We asked an AI agent to schedule cases so that early batches would reflect a range of difficulties across each dataset. We used task coverage and visual conditions as proxies for difficulty. We have not established that the subsets match the full difficulty distributions.

- **VeriEdit-Bench** · Each early batch scheduled one case per asset type and operation combination. The 177 paper cases span 100 source assets and all 22 groups, with 7–9 cases per group.
- **PaintBench** · Each batch rotated through the 20 tasks with staggered starting points. The 293 paper cases cover all eight visual conditions and 14–15 cases per task, spanning 40 of 160 task and condition combinations.
- **C³-Edit** · We prioritized Hard and Extreme. The pilot sampled across scene types, operation counts and constraint counts. Later batches interleaved the two levels in proportion to their remaining sizes. The 54 edits in the paper include 22 pilot cases.

## Inference code

The [code release](inference/) contains **64 recorded programs for 26 editing requests**, including intermediate revisions. Each program implements the denoising loop for its own request. The [local experiment driver](inference/study.py) supports a cycle of generation, itemized review, revision and selection. The reviewer supplies the visual judgments and a person or coding agent writes the next program.

Start with the [biplane](inference/scenes/hangar/AK101/program.py), the [four cockpit trials](inference/scenes/cockpit/), the [chess move](inference/scenes/chess/AL103/program.py) or the [mechanical solar system](inference/scenes/orrery/AP102/program.py). For C³-Edit item 1187, inspect [all 34 image-producing trials](inference/benchmarks/c3_0049/) and the [20 checks per image](inference/benchmarks/c3_0049/reviews.csv).

Run these checks from the repository root with Python 3.10+ and no model weights.

```sh
python inference/run.py check
python inference/trace.py --compare B017 B018
```

See [setup and replay](inference/README.md) for GPU and model requirements, the public runtime adapter and the scope of the release.

## Project page

Browse 15 development scenes, four recorded cockpit trials, two geometric measurements and four examples each from [C3-Edit](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/#c3-edit), [VeriEdit-Bench](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/#veriedit-bench) and [PaintBench](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/#paintbench). To view the bilingual page offline, download the repository and open [docs/index.html](docs/index.html). The download link under the measurements gives the experimental snapshot of 31 December 2026 (UTC+8).

Each benchmark example alternates between its input and selected edit, with the instruction below the image. Select either frame to hold it, or use the play button to resume. The page respects the browser’s reduced motion setting.

## How a Chain of Experiments works

1. Run the native editor once and inspect the image against the request and the source.
2. Identify a local error. Decide whether to keep the image or revise the inference program.
3. If revising, start a new 28-step trajectory from the same initial noise. The program can adjust conditioning, denoiser activations, velocity or latents. Decoded previews are available for inspection. Feeding edited pixels into generation and retouching the final image are prohibited.
4. Repeat as needed, then select one candidate before receiving any benchmark score.

For example, in VeriEdit-Bench case `chart_0003`, the first revision corrected the series colors but left stray marks in the white margin. The agent used the source chart to restrict the next latent update near the ink. It also increased the color penalty and the number of optimization steps.

| Post hoc margin diagnostic | Source | Native | First revision | Second revision |
| --- | ---: | ---: | ---: | ---: |
| Pixels with any channel below 230 | 0 | 785 | 396 | 0 |

The [margin check](analysis/chart_margins.csv) covers 551,520 pixels. The second revision scored 83.97 on the [benchmark](analysis/veriedit.csv). Several settings changed together, so this example cannot isolate the effect of the spatial constraint.

## Paired results

**Paper sample · 31 December 2026.** Each row compares the native output with the selected output for the same requests. The means give equal weight to task groups. The last three columns count individual requests.

| Benchmark and metric | Pairs | Native | Selected | Higher | Equal | Lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [VeriEdit-Bench](analysis/veriedit.csv) · H out of 100 | 177 | 19.31 | 80.26 | 168 | 8 | 1 |
| [PaintBench](analysis/paintbench.csv) · IoU (%) | 293 | 5.60 | 46.58 | 283 | 10 | 0 |

The selected edit scored higher in **451 of 470 pairs**. Mean PaintBench preservation accuracy rose from 67.64% to 91.66%. These subsets exclude pilot cases. The comparison includes extra computation and adaptive stopping. It cannot establish how much of the improvement came from local inspection alone.

A separate [C³-Edit evaluation](analysis/c3edit.csv) scored only selected images. Of 54 scored cases, 36 passed all instruction checks. The mean per-case instruction satisfaction rate was 92.88%. Target attribute preservation is scored separately. These cases have no paired native score.

## Run the analysis

Use Python 3.10 or newer from the repository root. The five analysis scripts and the verification command use the standard library and work offline.

```sh
python verify.py
```

The verifier checks the file digests in `SHA256SUMS`, recomputes the headline figures, matches case identifiers across revisions and replays, and runs five scripts in a temporary directory. For detailed output, run any of them directly.

| Command | What it computes |
| --- | --- |
| `python analysis/summarize.py` | Paired scores, component metrics, timing and sensitivity checks |
| `python analysis/chain_summary.py` | Revision counts, changes between attempts and self-review summaries |
| `python analysis/replay_summary.py` | Score differences and image agreement for one stored replay per selection |
| `python analysis/examples.py` | Diagnostics for individual examples and recovered timings |
| `python analysis/reference_tables.py` | Three comparison tables from published scores, written to `analysis/ref-*.tex` |

## Scope and attribution

The [analysis directory](analysis/) contains the manuscript's 26 ancillary files for recalculation from stored measurements. The separate inference release covers selected cases. Generating images requires compatible GPUs, the specified model weights and the original input. The optional [pixel measurement functions](analysis/pixel_metrics.py) require NumPy, aligned images and the PaintBench color conversion function.

See the [source and measurement notes](analysis/README.md) for benchmark versions and evaluation details. The analysis snapshot excludes benchmark images. The project page separately includes 12 benchmark inputs, their original instructions, the selected outputs and two additional PaintBench pairs, with source information in the page footer. Private correspondence and model weights are excluded. The [method history](analysis/method_history.md) describes the author's research decisions, the role of coding assistants and how the protocol evolved.

## License

The original source code in this repository is available under the [MIT License](LICENSE). You may use, modify and distribute it, including for commercial purposes. Include the copyright and permission notices in all copies or substantial portions of the software.

The MIT License here covers only the project's original code. Third-party code, model weights, benchmark datasets, images and other materials remain subject to their respective terms. See the [inference documentation](inference/README.md) and [benchmark sources](analysis/README.md) for details.

## Citation

If you use this work in your research, please cite the project.

> Haoyu Qiu. *Unlocking Precise Image Editing in Diffusion Models*. Zhejiang University, 2027.

[Citation metadata for the analysis companion](CITATION.cff)
