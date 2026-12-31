# Unlocking Precise Image Editing in Diffusion Models

**Haoyu Qiu · Zhejiang University**

[**Project page**](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/) · [Inference and experiments](inference/) · [Program index](inference/CASES.md) · [Analysis files](docs/files/analysis.zip?raw=1)

Can an editor move an object by the requested distance and still preserve its color and the background behind it? We study this question with a **Chain of Experiments (CoE)**. A coding agent tests and revises the denoising program for one editing request at a time. The weights of Qwen-Image-Edit-2511 stay frozen.

[Results](#paired-results) · [Run the analysis](#run-the-analysis) · [Data dictionary](analysis/README.md) · [Method history](analysis/method_history.md)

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

Each row compares the native output with the selected output for the same requests. The means give equal weight to task groups. The last three columns count individual requests.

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

When referring to this work, cite Haoyu Qiu, *Unlocking Precise Image Editing in Diffusion Models*, Zhejiang University. The [citation metadata](CITATION.cff) identifies the analysis companion.
