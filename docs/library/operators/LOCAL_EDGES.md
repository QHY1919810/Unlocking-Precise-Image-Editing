# Directional detail, smoothing and short shadows

[local_edges.py](local_edges.py) provides three NumPy operations adapted from early street-scene development experiments. They use a bounded grid. A feature on the right cannot reappear at the left edge through a circular shift.

| Editing problem | Operator | What it returns |
|---|---|---|
| A thin stroke loses contrast · 细线对比 | `paired_detail` | Signed, bounded correction from two neighbors on opposite sides |
| A narrow material strip needs smoothing · 分区平滑 | `strip_smoothing` | Correction toward a weighted mean along one axis |
| A raised edge needs a short shadow · 局部投影 | `offset_shadow` | Shifted and blurred coverage restricted to the receiving surface |

## Try a protected stripe

Run from the repository root with NumPy installed. Features have shape (channels, height, width). All masks are spatial weights in [0, 1].

```python
import numpy as np
from docs.library.operators.local_edges import (
    offset_shadow, paired_detail, strip_smoothing,
)

a = np.zeros((1, 7, 11))
a[:, :, 3] = .6
a[:, :, 6:] = .9
material = np.ones((7, 11))
material[:, 5] = 0

detail = paired_detail(a, material, direction="rows",
                       distance=1, gain=.3, limit=.1)
smooth = strip_smoothing(a, material, direction="rows", radius=4)
assert np.allclose(detail[:, :, 3], .1)
assert not smooth[:, :, 6:].any()
assert not detail[:, :, 5].any()

coverage = np.zeros_like(material)
coverage[1:5, 8:11] = 1
shadow = offset_shadow(coverage, material, offset=(1, 1), radius=1)
assert shadow.any()
assert not shadow[:, 0].any()
assert not shadow[coverage == 1].any()
```

## Choosing the region and direction

**Paired detail.** For vertical strokes, sample along rows. For horizontal strokes, sample along columns. At distance `d`, subtract the mean of the two displaced samples from the center. Multiply by `gain`, clip symmetrically to `limit`, then multiply by the center weight. The result can be added to the starting features. A positive gain can also amplify noise, halos and preexisting errors. Test a small gain on a known stroke and inspect both its dark and light sides.

Both samples and every site between them must be inside the grid and have positive weight. The outer `d` cells on each line receive zero correction. A small positive mask value still permits sampling. Set actual barriers to zero.

**Strip smoothing.** Add the returned correction to move each cell toward its local weighted mean within the specified radius. A weight controls both a sample's contribution to that mean and how far the sample itself moves. The interval stops at the nearest zero in either direction. This protects narrow separators even when the radius is larger than the gap. The method visits each distance up to the radius. Prefer small radii and inspect fine marks that might be softened.

**Offset shadow.** Supply a silhouette and an independent receiver mask. Positive integer offsets point right and down in (x, y) order. The shift drops out-of-frame coverage before a square box blur with zero padding. The result is multiplied by one minus the original coverage and by the receiver. The output can serve as a strength map. Decide the lighting direction, tint and intensity separately. This approximation has no depth or occlusion model.

## Scope and verification

Historical controllers used symmetric differences for small signs, weighted averages on narrow surfaces and shifted coverage for peeling material. This adaptation adds hard barriers and explicit edge handling. It does not reproduce the original pipelines or their schedules.

Run `python -m unittest discover -s tests -p test_local_edges.py -v`. Tests cover both axes, missing neighbors, discontinuous regions, partial weights, shadow direction, clipping and large radii. Check the actual output for duplicate edges or lost detail. Arithmetic consistency alone cannot establish a visual improvement.
