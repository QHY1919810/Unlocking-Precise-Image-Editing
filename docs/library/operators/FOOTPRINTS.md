# Region footprints

[NumPy implementation](footprints.py) · [Offline tests](../../../tests/test_footprints.py) · [Related masks](LOCALIZATION.md)

A narrow mark can fill only part of a feature cell. A single sample at the center can miss it entirely or give it too much weight. Estimate its coverage before deciding how much detail to soften.

```python
import numpy as np
from docs.library.operators.footprints import (
    affine_coverage, section_weights, soften_reference,
)

y, x = np.indices((12, 20))
mark = x == 6
coverage, valid = affine_coverage(mark, (3, 5), [[4, 0, 0], [0, 4, 0]], samples=4)
assert np.all(valid == 1) and np.all(coverage[:, 1] == .25)
v, u = np.indices(coverage.shape)
strip = section_weights(u, v, [(0, 0, 3), (3, 1, 4)], width=1)
reference = np.stack([u, v, (u+v) % 2])
out, strength = soften_reference(reference, [coverage*strip], radius=1,
                                 gain=.5, fixed=(v == 0))
assert np.all(out[:, 0] == reference[:, 0]) and strength.max() <= .125
```

## Follow a changing width

**section_weights** interpolates left and right bounds between successive heights. It measures horizontal clearance, so the taper width is horizontal even along steep sides. The span includes the first height and excludes the last. A section narrower than the ramp may never reach full coverage. At a zero-width tip the exact center has weight one half. Use [polygon_coverage](localization.py) for contours that can cross a scanline more than twice.

## Transfer a mask to another grid

**affine_coverage** takes a boolean source mask, output height and width, and an inverse affine matrix. Coordinates refer to cell corners. The matrix maps an output point (x, y, 1) to the corresponding source point. For each cell use a regular grid of midpoint samples on each axis. Source indices are the floors of the mapped coordinates.

Both returned fractions divide by the full number of samples. An excluded or out-of-bounds source contributes to neither fraction. A valid unmarked source contributes to support alone. A fixed destination returns two zeros. Inspect support before using coverage. Dividing by nonzero support answers a different question about the visible portion alone.

Work scales with the square of samples per axis. Compare two sampling rates on fine or tilted lines. Even dense regular sampling can alias periodic structure. This is a numerical estimate, not exact area integration.

## Reduce local reference detail

**soften_reference** uses finite C × H × W features and K × H × W numeric region weights in [0, 1]. Overlapping weights sum up to a cap of one. The scalar gain sets the maximum blend toward a clipped square average. Fixed sites are excluded from that average and retain their original values. Unselected neighbors can still supply context. Keep unrelated materials outside the averaging window or exclude them explicitly. Use the same initial reference for each gain to avoid accumulating blur.

## Evidence and scope

The scanline method adapts C³-Edit `c3_0079` B001. Cell sampling generalizes PaintBench `paint_0270` B001 and B002, leaving out the later revision's contrast compensation. Reference smoothing follows SceneLift hangar AK079, lines 188–196. The tests cover boundary conventions, sampling errors, overlapping masks and fixed sites. They measure array behavior only. No model gain is inferred.
