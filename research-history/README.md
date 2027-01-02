# Research history

## Preserving the lettering on Rong’an Street

**Experiment · 24 December 2026** &nbsp; / &nbsp; **Archive published · 3 January 2027** &nbsp; / &nbsp; UTC+8

Could an agent improve the lighting and materials in a street scene while keeping every sign and price legible? In this early experiment, Haoyu Qiu asked the agent to study one view over repeated attempts and inspect enlarged regions for errors. The agent chose how to revise the denoising program.

[Research notes in Chinese and English](research-notes.md) · [Original editing instruction](2026-12-24/audit/prompt.txt) · [Method history](../analysis/method_history.md)

| Input · view 11 | A · initial rendering |
|:---:|:---:|
| [![Low-poly street with a noodle shop, a blue street sign and two parked scooters](2026-12-24/source.png)](2026-12-24/source.png) | [![The lighting and pavement change, and lettering on the blue signs becomes distorted](2026-12-24/A.png)](2026-12-24/A.png) |

### What changed between attempts

In [D1](2026-12-24/D1.png), the agent aligned signs with the input and used an early prediction to recover a white stripe on a delivery box. Small menu prices remained difficult to read. In [D2](2026-12-24/audit/decision2.md), it tried to recover finer strokes by optimizing local latents through the frozen decoder.

| D2 · color artifacts around the signs | D3 · smaller updates and protection outside each region |
|:---:|:---:|
| [![D2 shows dark patches and colored fringes around the menu and street signs](2026-12-24/D2.png)](2026-12-24/D2.png) | [![D3 reduces the fringes around the blue signs but some menu prices remain unclear](2026-12-24/D3.png)](2026-12-24/D3.png) |

The color artifacts were already visible in the [D2 preview](2026-12-24/audit/D2_goal.png) before the last denoising step. The [next decision note](2026-12-24/audit/decision3.md) records how the agent revised the local fit. It reduced the initial learning rate from 0.11 to 0.009, tightened the componentwise update bound from 0.95 to 0.16 and penalized changes outside the target. Compare the [D3 preview](2026-12-24/audit/D3_goal.png) with the final output above.

### What the checks caught

The [original protocol](2026-12-24/audit/protocol.md) tracked 28 text regions. The table counts exact matches between the recorded OCR readings and reference strings in fixed boxes, after normalizing whitespace, case and decimal points. The recognizer itself matched 26 of 28 on the input. The agent could inspect the readings during development.

| Run | First step executed | Matches | Street sign (榕安街) | Menu price (18) | Records |
|:---|---:|---:|:---:|:---:|:---|
| [A](2026-12-24/A.png) | 1 | 5/28 | 格安街 | 13 | [Driver](2026-12-24/code/scene.py) · [Log](2026-12-24/audit/A.log) · [Steps](2026-12-24/audit/A.json) |
| [D1](2026-12-24/D1.png) | 23 | 10/28 | 榕安街 | 18 | [Code](2026-12-24/code/D1.py) · [Log](2026-12-24/audit/D1.log) · [Steps](2026-12-24/audit/D1.json) |
| [D2](2026-12-24/D2.png) | 27 | 4/28 | 福安街 | T | [Code](2026-12-24/code/D2.py) · [Log](2026-12-24/audit/D2.log) · [Steps](2026-12-24/audit/D2.json) |
| [D3](2026-12-24/D3.png) | 27 | 8/28 | 榕安街 | 11 | [Code](2026-12-24/code/D3.py) · [Log](2026-12-24/audit/D3.log) · [Steps](2026-12-24/audit/D3.json) |

D3 recovered the street name but still missed the price. D1 had the highest fixed-box count among these runs. Several settings changed together, so the comparison cannot isolate the effect of a single change. [All 28 readings](2026-12-24/fixed-box.csv) · [Reference boxes](2026-12-24/audit/targets.json) · [OCR code](2026-12-24/code/eval_view.py)

### Scope and verification

These four runs used Qwen-Image-Edit-2511 at 960 × 720, with seed 1216, guidance scale 4 and a 28-step schedule. D1 resumed from A after step 22. D2 and D3 both resumed from A after step 26. The pilot also used a spatially aligned copy of the input for guidance. The paper's paired evaluation starts each trial from the same initial noise and excludes these exploratory runs. This selection ends at D3, before later decoder experiments.

The images, scripts, logs, JSON files, original decision notes and prompt retain their archived bytes. The CSV extracts five columns of readings from the original evaluation, alongside the region IDs and references. The bilingual notes, this page and the verification files were prepared for this release. The logs use UTC. The dates document the project's own records and carry no independent timestamp certification.

From the repository root, run `python research-history/verify.py` with Python 3.10 or later. It checks the [file manifest](SHA256SUMS), output images, shared starting states and recorded OCR counts. The checks require no model or network access. The [historical scripts](2026-12-24/code/) document the interventions. A full rerun would also need the original model environment, loader, embeddings and saved states.
