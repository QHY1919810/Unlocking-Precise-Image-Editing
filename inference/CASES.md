# Program index

Run `python inference/run.py list` to see GPU counts. The commands below use the case IDs in the first column. Click a revision to inspect its full program, or open the case directory for the corresponding request files. An asterisk marks the default for replay.

Inputs link to the exact source PNGs. Results are recorded images and are never passed to the sampler. A program may use the same original source at several scales.

## Development scenes

| Case | Input | Programs | Recorded result |
| --- | --- | --- | --- |
| [`chess`](scenes/chess/) | [chess](../docs/assets/chess-input.png) | [AL103∗](scenes/chess/AL103/program.py) | [selected](../docs/assets/chess-ours.png) |
| [`cockpit`](scenes/cockpit/) | [cockpit](../docs/assets/cockpit-input.png) | [AM001](scenes/cockpit/AM001/program.py) · [AM002](scenes/cockpit/AM002/program.py) · [AM014](scenes/cockpit/AM014/program.py) · [AM103∗](scenes/cockpit/AM103/program.py) | [selected](../docs/assets/cockpit-ours.png) |
| [`concert`](scenes/concert/) | [concert](../docs/assets/concert-input.png) | [AF101∗](scenes/concert/AF101/program.py) | [selected](../docs/assets/concert-ours.png) |
| [`hangar`](scenes/hangar/) | [hangar](../docs/assets/hangar-input.png) | [AK101∗](scenes/hangar/AK101/program.py) | [selected](../docs/assets/hangar-ours.png) |
| [`helicopter`](scenes/helicopter/) | [helicopter](../docs/assets/helicopter-input.png) | [AN182∗](scenes/helicopter/AN182/program.py) | [illustrative](../docs/assets/helicopter-ours.png) |
| [`kowloon`](scenes/kowloon/) | [kowloon](../docs/assets/kowloon-input.png) | [AIN102∗](scenes/kowloon/AIN102/program.py) | [selected](../docs/assets/kowloon-ours.png) |
| [`orrery`](scenes/orrery/) | [orrery](../docs/assets/orrery-input.png) | [AP102∗](scenes/orrery/AP102/program.py) | [selected](../docs/assets/orrery-ours.png) |
| [`park`](scenes/park/) | [park](../docs/assets/park-input.png) | [AH103∗](scenes/park/AH103/program.py) | [selected](../docs/assets/park-ours.png) |
| [`station`](scenes/station/) | [station](../docs/assets/station-input.png) | [AJ107∗](scenes/station/AJ107/program.py) | [selected](../docs/assets/station-ours.png) |
| [`studio`](scenes/studio/) | [studio](../docs/assets/studio-input.png) | [AG104∗](scenes/studio/AG104/program.py) | [selected](../docs/assets/studio-ours.png) |
| [`wave`](scenes/wave/) | [wave](../docs/assets/wave-input.png) | [AO117∗](scenes/wave/AO117/program.py) | [selected](../docs/assets/wave-ours.png) |

## C3-Edit

| Case | Input | Programs | Recorded result |
| --- | --- | --- | --- |
| [`c3_0027`](benchmarks/c3_0027/) | [c3-737](../docs/assets/c3-737-input.png) | [B010∗](benchmarks/c3_0027/B010/program.py) | [selected](../docs/assets/c3-737-ours.png) |
| [`c3_0049`](benchmarks/c3_0049/) | [c3-1187](../docs/assets/c3-1187-input.png) | [Full trace](#market-trials) · [B018∗](benchmarks/c3_0049/B018/program.py) | [selected](../docs/assets/c3-1187-ours.png) |
| [`c3_0057`](benchmarks/c3_0057/) | [c3-896](../docs/assets/c3-896-input.png) | [B015∗](benchmarks/c3_0057/B015/program.py) | [selected](../docs/assets/c3-896-ours.png) |
| [`c3_0058`](benchmarks/c3_0058/) | [c3-723](../docs/assets/c3-723-input.png) | [B006∗](benchmarks/c3_0058/B006/program.py) | [selected](../docs/assets/c3-723-ours.png) |

## VeriEdit-Bench

| Case | Input | Programs | Recorded result |
| --- | --- | --- | --- |
| [`chart_0003`](benchmarks/chart_0003/) | External source | [B000](benchmarks/chart_0003/B000/program.py) · [B001](benchmarks/chart_0003/B001/program.py) · [B002∗](benchmarks/chart_0003/B002/program.py) | See [diagnostics](../analysis/chart_margins.csv) |
| [`chart_0048`](benchmarks/chart_0048/) | [chart-0048](../docs/assets/chart-0048-input.png) | [B001∗](benchmarks/chart_0048/B001/program.py) | [selected](../docs/assets/chart-0048-ours.png) |
| [`ppt_0076`](benchmarks/ppt_0076/) | [ppt-0076](../docs/assets/ppt-0076-input.png) | [B002∗](benchmarks/ppt_0076/B002/program.py) | [selected](../docs/assets/ppt-0076-ours.png) |
| [`svg_0037`](benchmarks/svg_0037/) | [svg-0037](../docs/assets/svg-0037-input.png) | [B004∗](benchmarks/svg_0037/B004/program.py) | [selected](../docs/assets/svg-0037-ours.png) |
| [`web_0261`](benchmarks/web_0261/) | [web-0261](../docs/assets/web-0261-input.png) | [B002∗](benchmarks/web_0261/B002/program.py) | [selected](../docs/assets/web-0261-ours.png) |

## PaintBench

| Case | Input | Programs | Recorded result |
| --- | --- | --- | --- |
| [`paint_0046`](benchmarks/paint_0046/) | [heart](../docs/assets/heart-input.png) | [B001∗](benchmarks/paint_0046/B001/program.py) | [selected](../docs/assets/heart-selected.png) |
| [`paint_0061`](benchmarks/paint_0061/) | [paint-0061](../docs/assets/paint-0061-input.png) | [B001∗](benchmarks/paint_0061/B001/program.py) | [selected](../docs/assets/paint-0061-ours.png) |
| [`paint_0071`](benchmarks/paint_0071/) | [paint-0071](../docs/assets/paint-0071-input.png) | [B001∗](benchmarks/paint_0071/B001/program.py) | [selected](../docs/assets/paint-0071-ours.png) |
| [`paint_0095`](benchmarks/paint_0095/) | [paint-0095](../docs/assets/paint-0095-input.png) | [B001∗](benchmarks/paint_0095/B001/program.py) | [selected](../docs/assets/paint-0095-ours.png) |
| [`paint_0132`](benchmarks/paint_0132/) | [paint-0132](../docs/assets/paint-0132-input.png) | [B001∗](benchmarks/paint_0132/B001/program.py) | [selected](../docs/assets/paint-0132-ours.png) |
| [`paint_0273`](benchmarks/paint_0273/) | [triangle](../docs/assets/triangle-input.png) | [B001∗](benchmarks/paint_0273/B001/program.py) | [selected](../docs/assets/triangle-selected.png) |

## Market trials

C³-Edit 1187 is `c3_0049` in the experiment ledger. B000 is the native run. B021 produced no image. The selected program is B018. See the [criteria](benchmarks/c3_0049/requirements.csv) and [item-level statuses](benchmarks/c3_0049/reviews.csv).

| Trial | Request | Self-review passes out of 20 |
| --- | --- | ---: |
| [B000](benchmarks/c3_0049/B000/program.py) | [parameters](benchmarks/c3_0049/B000/request.json) | 7 |
| [B001](benchmarks/c3_0049/B001/program.py) | [parameters](benchmarks/c3_0049/B001/request.json) | 4 |
| [B002](benchmarks/c3_0049/B002/program.py) | [parameters](benchmarks/c3_0049/B002/request.json) | 6 |
| [B003](benchmarks/c3_0049/B003/program.py) | [parameters](benchmarks/c3_0049/B003/request.json) | 5 |
| [B004](benchmarks/c3_0049/B004/program.py) | [parameters](benchmarks/c3_0049/B004/request.json) | 6 |
| [B005](benchmarks/c3_0049/B005/program.py) | [parameters](benchmarks/c3_0049/B005/request.json) | 8 |
| [B006](benchmarks/c3_0049/B006/program.py) | [parameters](benchmarks/c3_0049/B006/request.json) | 8 |
| [B007](benchmarks/c3_0049/B007/program.py) | [parameters](benchmarks/c3_0049/B007/request.json) | 13 |
| [B008](benchmarks/c3_0049/B008/program.py) | [parameters](benchmarks/c3_0049/B008/request.json) | 10 |
| [B009](benchmarks/c3_0049/B009/program.py) | [parameters](benchmarks/c3_0049/B009/request.json) | 13 |
| [B010](benchmarks/c3_0049/B010/program.py) | [parameters](benchmarks/c3_0049/B010/request.json) | 14 |
| [B011](benchmarks/c3_0049/B011/program.py) | [parameters](benchmarks/c3_0049/B011/request.json) | 14 |
| [B012](benchmarks/c3_0049/B012/program.py) | [parameters](benchmarks/c3_0049/B012/request.json) | 13 |
| [B013](benchmarks/c3_0049/B013/program.py) | [parameters](benchmarks/c3_0049/B013/request.json) | 12 |
| [B014](benchmarks/c3_0049/B014/program.py) | [parameters](benchmarks/c3_0049/B014/request.json) | 14 |
| [B015](benchmarks/c3_0049/B015/program.py) | [parameters](benchmarks/c3_0049/B015/request.json) | 15 |
| [B016](benchmarks/c3_0049/B016/program.py) | [parameters](benchmarks/c3_0049/B016/request.json) | 18 |
| [B017](benchmarks/c3_0049/B017/program.py) | [parameters](benchmarks/c3_0049/B017/request.json) | 17 |
| [B018∗](benchmarks/c3_0049/B018/program.py) | [parameters](benchmarks/c3_0049/B018/request.json) | 19 |
| [B019](benchmarks/c3_0049/B019/program.py) | [parameters](benchmarks/c3_0049/B019/request.json) | 19 |
| [B020](benchmarks/c3_0049/B020/program.py) | [parameters](benchmarks/c3_0049/B020/request.json) | 18 |
| [B022](benchmarks/c3_0049/B022/program.py) | [parameters](benchmarks/c3_0049/B022/request.json) | 16 |
| [B023](benchmarks/c3_0049/B023/program.py) | [parameters](benchmarks/c3_0049/B023/request.json) | 19 |
| [B024](benchmarks/c3_0049/B024/program.py) | [parameters](benchmarks/c3_0049/B024/request.json) | 19 |
| [B025](benchmarks/c3_0049/B025/program.py) | [parameters](benchmarks/c3_0049/B025/request.json) | 18 |
| [B026](benchmarks/c3_0049/B026/program.py) | [parameters](benchmarks/c3_0049/B026/request.json) | 19 |
| [B027](benchmarks/c3_0049/B027/program.py) | [parameters](benchmarks/c3_0049/B027/request.json) | 19 |
| [B028](benchmarks/c3_0049/B028/program.py) | [parameters](benchmarks/c3_0049/B028/request.json) | 17 |
| [B029](benchmarks/c3_0049/B029/program.py) | [parameters](benchmarks/c3_0049/B029/request.json) | 16 |
| [B030](benchmarks/c3_0049/B030/program.py) | [parameters](benchmarks/c3_0049/B030/request.json) | 19 |
| [B031](benchmarks/c3_0049/B031/program.py) | [parameters](benchmarks/c3_0049/B031/request.json) | 18 |
| [B032](benchmarks/c3_0049/B032/program.py) | [parameters](benchmarks/c3_0049/B032/request.json) | 18 |
| [B033](benchmarks/c3_0049/B033/program.py) | [parameters](benchmarks/c3_0049/B033/request.json) | 18 |
| [B034](benchmarks/c3_0049/B034/program.py) | [parameters](benchmarks/c3_0049/B034/request.json) | 18 |
