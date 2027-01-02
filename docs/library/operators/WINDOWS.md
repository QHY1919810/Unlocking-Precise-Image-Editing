# Visibility and detail

[Implementation](windows.py) · [Offline tests](../../../tests/test_windows.py) · [Viewpoint grids](FLIGHT.md)

A viewpoint change can move the scene behind a stationary cockpit frame. Keep source occlusions separate from destination protection. This example interpolates a narrow gap in a background feature map and checks the texture outside the excluded region. All features and masks come from the current scene.

```python
import numpy as np
from docs.library.operators.windows import (
    window_union, pane_weights, bridge_columns, block_detail,
)

y, x = np.indices((16, 24))
a = np.stack([x, y, 2*x+y]).astype(float)
missing = (x >= 8) & (x <= 9)
a[:, missing] = 0
guard = window_union(x, y, [[3, 12, 20, 15]], feather=2)
fixed = guard == 1
opening = pane_weights([y-1, 12-y], [2, 2], obstacles=[guard], fixed=fixed)
background, filled = bridge_columns(a, missing, max_gap=2, fixed=fixed)
assert background[0, 4, 8] == 8 and not filled[fixed].any()
assert not opening[fixed].any()
power, counts = block_detail(background, [.3, .6, .1], block=(5, 6),
                             radius=1, floor=1e-6, excluded=fixed | missing)
assert counts.sum() == (~(fixed | missing)).sum()
```

## Keep instruments and openings distinct

* **window_union** takes H × W coordinate fields and one or more rows of left, top, right, bottom bounds. It gives full weight inside each rectangle. The exterior taper is a cubic smoothstep of the minimum signed side clearance, so corners have square level sets. The maximum prevents double weighting where rectangles overlap. A fixed mask zeros selected sites. To use the result as protection, multiply the edit weight by 1 − guard.
* **pane_weights** takes one signed clearance field per constraint, positive into the opening. Each ramps from zero at minus half its transition width to one at plus half. Multiply the ramps and all obstacle complements. A hard fixed mask wins. Overlapping soft constraints can darken a corner. Calibrate widths in the same units as their fields. Boolean protection masks and real obstacle coverages serve different roles.

## Decide whether a gap is safe to interpolate

**bridge_columns** operates on C × H × W features. Mark missing columns separately in each row. Interpolate only runs no wider than max_gap with a visible sample on each side. The boolean filled output identifies usable results. A fixed cell inside or bordering a gap prevents the fill. Unresolved cells keep their original value. For irregular holes see [fill_vacancies](linkage.py). Do not interpolate across depth discontinuities or infer hidden lettering from a linear blend.

Even a single missing column can hide a complete stroke. The filled mask only confirms two-sided support. Before using the result, hide a visible strip nearby and compare its reconstruction with the known features. If it crosses a distinct mark, protect the mark or leave that gap unresolved.

## Check local texture

**block_detail** projects channels onto a supplied nonzero vector without normalizing it. It subtracts a local square mean and reports the root mean square of the residual with a positive variance floor. Each block has a height and width. Bottom and right partial blocks are included. Excluded sites participate in neither the local mean nor block pooling. Always inspect counts. A single valid sample can have zero contrast, and an empty block returns zero even with a positive floor. Compare aligned inputs with the same masks and settings. Matching energy alone cannot verify edge position, sign or identity.

## Evidence

The selection follows SceneLift helicopter AN182, lines 98–110. Opening constraints and interpolated missing columns adapt cockpit AM103, lines 100–110 and 120–130. The horizontal interpolation uses integer runs and hard barriers in place of scene-specific continuous sampling and blending. Block detail adapts a separate reconstruction measurement. It pools a single projected signal over disjoint blocks. The hangar AK101 controller uses a sliding multichannel comparison, available in [detail_correction](flight.py). The checks cover array behavior and protection, without measuring model quality.

