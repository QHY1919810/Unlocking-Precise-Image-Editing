# Contrast, thin structures and fine detail

Use the [NumPy operators](structure.py) on aligned C × H × W feature
arrays. Choose all spatial masks, sample locations and feature scales on
the current input. Each function returns new arrays. None runs a model.

## Keep feature strength while changing local direction

`surface_contrast(features, region, strength=..., protected=...)`
compares each interior vector with the average of its four axial neighbors.
It adds their difference times the nonnegative strength and the H × W
region weight in [0, 1], then rescales to the original vector norm.

The boolean result alongside the field identifies eligible centers. Zero
vectors and near-cancelled proposals are skipped. Region weights control
where updates occur. To exclude a site from neighboring reads too, mark
it in the optional boolean protected mask. This disables the whole cross
at that site and at its axial neighbors. Borders are unchanged.

A scalar channel can only retain its value or flip sign under this
normalization. A parallel update can vanish even in multiple channels.
Inspect direction and noise in addition to norm.

## Sample along a narrow feature

`sample_structure(features, xy, offset, material, side_weight=..., pull=...,
limit=..., fixed=..., occluded=...)` uses H × W × 2 inverse source
coordinates in (x, y) pixel-center units. Supply an offset along the
feature, either one pair or a field of pairs. The three locations are
the center and center ± offset. Each side receives weight w in (0, .5)
and the center receives 1−2w. The weighted mean is adjusted toward a
caller-supplied vector with one material value per channel.

    result = mean + pull * clip(material - mean, -limit, limit)

Use pull in [0, 1] and a positive limit. The cap bounds the pull term
per channel. The sampling displacement is independent of that bound.
The returned mask requires usable support at all three locations. Fixed
or unsupported destinations retain their original features. Use separate
boolean destination and source masks as in [visible sampling](FLIGHT.md).
Partial occlusion can shift the sample centroid. [Check the surviving
weights](GEOMETRY.md) at all three points near a boundary. A tangent that
crosses into another material can blur a thin line.

## Penalize local detail loss

`detail_loss(reference, observed, region, strength=...)` returns a scalar
cost and a gradient with respect to the observation. Let d be the observed
minus reference field. Compute a clipped 3 × 3 average A using the H × W
region weights in [0, 1]. At least one site needs positive weight. Average
the following quantity over channels and supported sites using the same
weights.

    d² + strength * (d - A(d))²

Strength is nonnegative. The derivative uses the transpose of the local
average because window mass varies at borders and mask holes. Zero-weight
cells have zero gradient and do not enter neighboring statistics.
An isolated site contributes only the pointwise term. A hole one pixel
wide does not imply full isolation across diagonal neighbors. Use
registered features, since small alignment errors can dominate this cost.

## Example

```python
import numpy as np
from docs.library.operators.structure import detail_loss, sample_structure, surface_contrast

y, x = np.indices((5, 7), dtype=float)
xy = np.stack((x, y), axis=-1)
field = np.stack((x/6, y/4, (x == 3).astype(float)))
region = (x == 3).astype(float)
out, eligible = surface_contrast(field, region, strength=.25)
line, valid = sample_structure(out, xy, [0, 1], [.5, .5, 1],
                               side_weight=.2, pull=.3, limit=.1, fixed=x != 3)
loss, grad = detail_loss(field, line, region, strength=1)
assert eligible.sum() == valid.sum() == 3
assert loss >= 0 and np.all(grad[:, x != 3] == 0)
```

The contrast and sampling rules adapt the helicopter case
[AN182 activation update](../../../inference/scenes/helicopter/AN182/program.py#L651-L671)
and [structural sampling](../../../inference/scenes/helicopter/AN182/program.py#L299-L315).
The sampling interface uses bilinear interpolation, explicit support and
a supplied material vector. The loss generalizes a local relighting
objective to exclude masked neighbors and normalize by total mass.
[Offline tests](../../../tests/test_structure.py) cover component limits,
preservation, cancellation and gradients. Model improvement requires a
separate evaluation.

