# PIECE image-editing operators

Search the development experiments by the error you see. For example, a shop price can drift even though the rest of a scene looks correct. Compare regional stroke protection (02), endpoint correction (04) and a late local update (27). Define the protected text and the allowed change before choosing a method.

**Quick links** · [PIECE Skill](../../../.agents/skills/piece/SKILL.md) · [New image workflow](../../adaptation.md) · [Current protocol](../../method.md) · [Machine-readable catalog](index.json) · [Function index](snippets.json)

## Choose a starting point

**Paired row observations** · [Align sampled positions and report missing or nonfinite rows](ROWCHECK.md) with a [NumPy diagnostic](rowcheck.py).

**Narrow lettering gaps** · [Compare local means and protect neighboring marks](SEPARATION.md) with a [NumPy loss and gradient](separation.py).

**Boundary sampling** · [Packed change counts and budgeted measurement rows](PROBES.md) with [NumPy operators](probes.py).

**Colored highlights** · [Channel deficits and protected light targets](HIGHLIGHTS.md) with [NumPy operators](highlights.py).

**Overlapping guidance** · [Prediction drift and shared detail](GUIDANCE.md) with [NumPy operators](guidance.py).

**Exposed surfaces** · [Side strips and detail in curved bands](STRIPS.md) with [NumPy operators](strips.py).

**Contact geometry** · [Projected caps and edge evidence](CAPS.md) with [NumPy operators](caps.py).

**Fine markings** · [Frequency moments, isolated points and ink projection](PATTERNS.md) with [NumPy operators](patterns.py).

**Moving edges** · [Stroke protection, directional falloff and revealed detail](REVEAL.md) with [NumPy operators](reveal.py).

**Local recomputation** · [Context windows, boundary checks and detail peaks](NEIGHBORHOODS.md) with [NumPy operators](neighborhoods.py).

**Motion and visibility** · [Contact masks, optimizer history and direction-aware features](TRACKING.md) with [NumPy operators](tracking.py).

**Image-to-video** · [Motion masks, verified parent state and full refresh](TEMPORAL.md) with [NumPy operators](temporal.py).

**Thin structures** · [Shaft smoothing, polyline support and local magnification](RAILS.md) with [NumPy operators](rails.py).

**Region footprints** · [Interpolate scanlines, estimate transformed cell coverage and soften reference features](FOOTPRINTS.md) with [NumPy operators](footprints.py).

**Localized corrections** · [Control spill, anchor a bias estimate, feather a polygon and check motion](LOCALIZATION.md) with [NumPy operators](localization.py).

**Relighting checks** · [Move a color transition, suppress a line cast and check detail at multiple scales](RELIGHTING.md) with [NumPy operators](relighting.py).

**Aircraft lighting and alignment** · [Calibrate haze, align shifted predictions, isolate line detail and project rings](AIRCRAFT.md) with [NumPy operators](aircraft.py).

**Visibility and detail** · [Protect instruments, bridge narrow occlusions and measure texture](WINDOWS.md) with [NumPy window operators](windows.py).

**Border sampling** · [Handle borders, estimate profiles and measure robust residuals](SAMPLING.md) with [NumPy operators](sampling.py).

**Spatial support** · [Choose reliable regions, extract smooth modes and locate local errors](SUPPORT.md) with [NumPy measurements](support.py).

**Color calibration** · [Measure color mixtures, map feature changes and separate tint from brightness](CHROMATIC.md) with [NumPy color operators](chromatic.py).

**Panel and tile boundaries** · [Rotate a display, sample stripes and check tile seams](BOUNDARIES.md) with [NumPy maps and diagnostics](boundaries.py).

**Fine structure** · [Control local contrast, sample thin features and measure detail loss](STRUCTURE.md) with [NumPy feature operators](structure.py).

**Warp geometry** · [Check folds, reduce a grid step, inspect visible taps and measure contour offsets](GEOMETRY.md) with [NumPy geometry functions](geometry.py).

**Regional calibration** · [Select shared material, compare directed edges and balance flat tones](CALIBRATION.md) with [NumPy weights and gradients](calibration.py).

**Signal checks** · [Compare periodic shifts, faded strokes and fine detail](SIGNALS.md) with [NumPy measurements](signals.py).

**Color and outlines** · [Inspect local contrast, channel bias and spacing along an ellipse](DIAGNOSTICS.md) with [three NumPy measurements](diagnostics.py) from C³-Edit, PaintBench and VeriEdit.

**Reflections and curved strips** · [Compare mirrored features, follow a curved band or reproject layers](CORRESPONDENCE.md) with [three NumPy functions](correspondence.py) from the C³-Edit pilot.

**Regional losses** · [Check displacement, palette fidelity and tone ramps](OBJECTIVES.md) with [three NumPy losses and their derivatives](objectives.py) adapted from VeriEdit Strict and the PaintBench pilot.

**Panel registration** · [Rectify a plane, fit row and column exchanges or locate a small mark](REGISTRATION.md) with [three NumPy functions](registration.py) from RISE12 and VeriEdit VE8.

**Surface measurements and tiles** · [Measure folds and dark marks or combine overlapping changes](SURFACES.md) with [three NumPy functions](surfaces.py) adapted from earlier fabric, herbal shop and rendering experiments.

**Local residuals** · [Reduce contour errors, remove a sampled cast or inspect new detail](RESIDUALS.md) with [three NumPy functions](residuals.py) from the park, wave and station experiments.

**Local frequency bands** · [Compare detail across similar regions or recover aligned strokes](BANDS.md) using [two NumPy corrections](bands.py) from the chess and Kowloon experiments.

**Local alignment and surfaces** · [Align detail, match material statistics and adjust contact tone](APPEARANCE.md) with [three NumPy operators](appearance.py) from the concert and studio experiments.

**Connected parts** · [Move a linkage without stretching the shaft width](LINKAGE.md) with [NumPy operators](linkage.py) for inverse coordinates, vacancy filling and ordered joint placement.

**Thin lines and local shadows** · [Choose a sampling direction and protect material boundaries](LOCAL_EDGES.md) with [three NumPy operators](local_edges.py) for directional contrast, strip smoothing and shifted coverage.

**Texture across overlapping crops** · [Align multiscale texture and protect other materials](TEXTURE.md) with [two NumPy functions](texture.py) adapted from earlier street-scene experiments.

**Fixed marks on moving fields** · [Move a background behind an indicator without duplicating it](OVERLAY.md) using the [transition fit and overlay transport](overlay.py) adapted from the cockpit experiment.

**Window light and highlights** · [Estimate directional spill, compare two reference patches and isolate bright detail](ILLUMINATION.md) with [three NumPy functions](illumination.py) from the cockpit and hangar experiments.

**Viewpoint and light changes** · [Try six NumPy feature operators](FLIGHT.md) from helicopter, cockpit and hangar experiments. [flight.py](flight.py) covers layered motion, camera rotation, visibility, a same-scene patch fit, [masked backprojection](FLIGHT.md#refine-coarse-features-against-a-fine-target) and detail protection. The original method-card archive remains separately available below.

| Download | Contents | Intended use |
|---|---|---|
| [operators.tar.xz](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/library/operators/operators.tar.xz) | 44 method cards, 21 editing operators, 3 diagnostics and 54 tests | Start here for offline NumPy examples and the bilingual search tool. |
| [fragments.tar.xz](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/library/operators/fragments.tar.xz) | 653 unique function excerpts from development scripts | Inspect possible adaptations for lighting, texture, lettering, geometry and denoising. |
| [agent-history.tar.xz](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/library/operators/agent-history.tar.xz) | 10 historical versions of the research agent and Qwen controller from RA01-18-PHOTO through RA01-24R | Compare experimental protocols, intervention interfaces, review steps and stop criteria. |

Every archive has a byte count and SHA-256 in [index.json](index.json). The historical collection covers earlier work on street scenes and related experiments. These counts describe source material. They do not measure successful edits, independent discoveries or benchmark coverage.

## Run the NumPy example

From this directory in a checkout, use Python 3.10+ in a fresh environment. The guide needs only the standard library. The example and tests also use NumPy. Extract into a new directory.

```sh
python -m tarfile -e operators.tar.xz extracted
cd extracted/operators
python -X utf8 guide.py sign --code
python -X utf8 guide.py 文字 --json
python -X utf8 guide.py 35
python -m pip install -r requirements.txt
python -m unittest discover
python -X utf8 example.py
```

The example compares two interventions on synthetic tensors. One changes the velocity before the scheduler update. The other returns the next state directly. Applying both as velocity corrections would change the meaning of the second operation. No model weights or images are needed.

## Retrieve a function from an agent

From the repository root, run `python docs/library/operators/lookup.py lighting glint --json` and pass a returned ID to `python docs/library/operators/lookup.py --show ID` to print the source.

Read [index.json](index.json) first. Each card has an English title and access mode, Chinese notes on applicability (`when`), implementation (`method`), evidence, caveats and a proposed follow-up (`trial`). The `function` and `file` fields point into `operators.tar.xz` when an implementation is available. A blank function denotes a method note. A trial suggestion is a hypothesis. A card can describe a failure.

When a card is too general, look up a function in [snippets.json](snippets.json). This example prints a source excerpt without executing it. Run it from the directory containing this README.

```python
import json
import tarfile
from pathlib import Path

records = json.loads(Path("snippets.json").read_text(encoding="utf-8"))
hits = [r for r in records if "lighting" in r["tags"] and r["name"] == "glint"]
hit = min(hits, key=lambda r: len(r["requires"]))
print(hit["name"], hit["groups"], hit["requires"])
with tarfile.open("fragments.tar.xz") as archive:
    member = f"fragments/{hit['id']}.py.txt"
    print(archive.extractfile(member).read().decode("utf-8"))
```

`groups` gives historical experiment labels. Tags come from identifiers in the code. `requires` lists names that static analysis found outside the function. These can include variables supplied by an enclosing scope. The fragment ID identifies normalized source. Repeated bodies share one ID. Excerpts omit their wrappers, imports, decorators and comments. Drafts and intermediate trials are included. Each excerpt passed Python syntax compilation. Its behavior on another image remains untested.

## Adapt one operation

1. Establish a native baseline. Record the exact task, initial noise, coordinate system, protected regions and failure criterion.
2. Read the candidate and its test. Check whether it accepts image pixels, latent features, velocities or gradients. Confirm the step numbering, normalization and the mask convention.
3. Recreate the missing context on synthetic inputs. Test an empty mask and a bounded change inside the intended region. Check neighboring regions for changes.
4. Make one permitted change and compare against the baseline under the same seed. Inspect the final image and retain the failure mode alongside any improvement.

**Experimental boundaries.** The historical archive includes interfaces explored under different permissions. In particular, some early studies modified decoder features, used edited pixel inputs or combined multiple trajectories. These are outside the current PIECE protocol. Check the [current method](../../method.md) and the rules of your target task before adapting code. For a supported replay, use the [inference guide](../../../inference/README.md).

The archive preserves historical agent manuals as research documentation. It omits vendor source and patches, model weights, original images, trial logs, machine configuration and private correspondence. Some installation commands in the archived manuals depend on those omitted files. Use the current Skill for new requests. The project's original code is covered by the [repository license](../../../LICENSE).

## Find an editing technique

| ID | Task | 中文检索 | Function |
|---|---|---|---|
| 01 | Align reference features and the output grid before fixing global drift | 参考图与输出网格对齐 | Method note |
| 02 | Protect small text strokes and geometry with separate masks | 字形和轮廓分开回拉 | `early_ops.g_r04_step` |
| 03 | Keep sign lettering during day-to-night relighting | 保笔画，放开夜间曝光 | `early_ops.f5_frequency_step` |
| 04 | Correct flow velocity from a clean endpoint to preserve fine detail | 用干净端点误差修正速度 | `mid_ops.k2_preserve_detail` |
| 05 | Match local exposure with a surrounding ring on wet roads | 用邻域估计环境光偏差 | `mid_ops.l131_match_context` |
| 06 | Suppress false lights while keeping reflections and ripples | 抑制假光源，保留水纹 | `research_ops.q033_road_delta` |
| 07 | Release old lettering locally for sign text replacement | 只释放要换掉的旧字 | `mid_ops.m2_prepare_reference` |
| 08 | Measure and compensate for VAE loss of thin strokes | 补偿 VAE 吞掉的细笔 | `new_ops.compensate_vae_input` |
| 09 | Schedule independent text regions at different denoising steps | 按区域分开编码和生效时段 | Method note |
| 10 | Extract material changes from two velocity predictions on the same state | 同一状态下提取材质差分 | `new_ops.material_velocity_delta` |
| 11 | Match lighting between a pair of similar objects | 借同类物件的明暗起伏 | `new_ops.paired_light_delta` |
| 12 | Guard narrow character gaps with pixel-pair contrasts | 用关键像素对约束笔画 | Method note |
| 13 | Test alternative initial states for a digit gap loss | 两种初值竞争，保留笔画间隙 | `research_ops.s059_ink_loss` |
| 14 | Preserve foreground occlusion while restoring background signs | 前景跟当前预测，背景跟原图 | Method note |
| 15 | Separate material aging targets by object | 按物体分层生成老化目标 | Method note |
| 16 | Reduce optimization steps when image quality stalls | 缩短求解链，检查多算是否值得 | Method note |
| 17 | Compare source strokes with generated lighting at decode time | 源图笔画与生成光照共同拟合 | `early_ops.d4_guide` |
| 18 | Use one robust displacement field at multiple feature scales | 多层特征共用稳健位移场 | Method note |
| 19 | Study style and stroke fidelity with cached decoder features | 重用末段缓存，分离风格和线条 | Method note |
| 20 | Study lighting transfer between separately generated candidates | 从另一候选提取照明变化 | Method note |
| 21 | Audit prompts for the location, old text and replacement text | 指明原字、位置和替换关系 | `audit.request_diff` |
| 22 | Measure crushed shadows and clipped highlights in fixed crops | 用固定区域诊断黑影和过曝 | `audit.t_light_stats` |
| 23 | Check whole-line text accuracy and character edit distance | 同时统计整行命中和字符距离 | `audit.text_audit` |
| 24 | Separate experimental progress from delivery criteria | 分开记录研究进步和交付资格 | Method note |
| 25 | Control for sample budget when testing transfer | 用等预算对照检验历史价值 | Method note |
| 26 | Reduce directional panel artifacts while preserving reflections | 按方向削弱不该保留的结构 | `late_ops.o066_panel_reference` |
| 27 | Apply a local text correction at the final integration step | 把局部改字推迟到最后一次积分 | `late_ops.p049_last_delta` |
| 28 | Limit prompt changes in regions at risk of hallucination | 只在高风险区域撤销新提示 | `late_ops.q048_protect` |
| 29 | Protect the holes and waist of the digit eight | 给数字的空洞和连接笔画不同权重 | `late_ops.r047_eight_target` |
| 30 | Derive contrast constraints for lettering from reference edges | 自动选取需要保留的亮暗关系 | `late_ops.s075_edge_loss` |
| 31 | Simplify relighting prompts and restore one constraint at a time | 先删光照清单，再逐项加保真条件 | Method note |
| 32 | Bind a price to the correct shop using adjacent objects | 用相邻实体把价格绑定到正确店铺 | Method note |
| 33 | Describe relative positions to preserve scene layout | 把场景中不能丢的物件写成空间关系 | Method note |
| 34 | Compare prompt search with fixed-prompt resampling | 把提示搜索和固定提示重抽分开评测 | Method note |
| 35 | Reduce periodic road texture with a local phase loss | 减弱湿路点阵，保留砂石与水迹 | `photo_op.phase_loss_grad` |
| 36 | Project dappled tree shadows from canopy transmission | 让路面树影随树冠透光变化 | `photo_rs.r095_canopy_rays` |
| 37 | Blend shelf detail separately from protected window lettering | 让保护文字与增强货架各用一路提示 | `photo_q.q107_accent` |
| 38 | Add bounce light near visible edges in deep shadows | 让暗处的补光跟着可见亮边走 | `photo_rs.s133_bounce_fill` |
| 39 | Recover row-wise brick shading without altering counter edges | 沿墙砖行向恢复明暗，避开柜台边角 | `photo_op.row_velocity_delta` |
| 40 | Test a sign reversal of low-frequency material changes | 反转材质差里的低频分量 | Method note |
| 41 | Limit red color spill by object part | 按部件限制多余的红色 | Method note |
| 42 | Describe only visible letters on an occluded sign | 只说树干两侧露出的字 | Method note |
| 43 | Disambiguate neighboring storefronts and equipment | 把相邻店铺的招牌和设备分开定位 | Method note |
| 44 | Review factual preservation and photographic realism separately | 分开记录事实保真和整街摄影感 | Method note |
