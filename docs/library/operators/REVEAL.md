# Protecting a moving edge and evaluating revealed detail

The [NumPy operators](reveal.py) separate four decisions. Protect stationary
strokes, narrow the moving mask where background leakage matters, estimate
low frequencies in newly exposed cells and compare small-scale texture.
They work on feature grids from the current scene.

## Select support and estimate background

`static_clearance` measures the minimum margin to circular outlines and
round-ended segments. Use positive clearance for unprotected cells.
The center of a thin ring can be unprotected. In overlaps, the minimum
margin need not be the distance to the outer boundary of the union.

`directional_feather` mixes two smooth falloffs. Supply the outward distance
and the signed projection onto the motion direction. For a tighter front,
reduce the leading interval. A shorter falloff can also cut off real detail.
Inspect both sides and reverse the direction if motion reverses.

```python
import numpy as np
from docs.library.operators.reveal import (
    static_clearance, directional_feather, reveal_plane, texture_moments,
)

y, x = np.indices((32, 40))
xy = np.stack((x, y), axis=-1)
fixed = static_clearance(xy, rings=[(9, 16, 5, 1)]) <= 0
distance = np.hypot(x-19, y-15)
mask = directional_feather(distance, y-15, trailing=(6, 9), leading=(6, 7),
                           transition=(-2, 3), fixed=fixed)
exposed = (distance <= 6) & (np.hypot(x-19, y-18) > 6) & ~fixed
known = (distance > 8) & ~fixed
features = np.stack([x/40., y/32.])
prior, supported = reveal_plane(features, known, exposed, radius=8,
                                bandwidth=4, ridge=.05, limit=.1)
assert supported.any() and not mask[fixed].any()
np.testing.assert_array_equal(prior[:, ~supported], features[:, ~supported])

mean, second, count = texture_moments(features[0], [(1, 0), (0, 1)],
                                      radius=2, scale=.03, excluded=fixed)
variance = np.maximum(0, second - mean**2)
```

The plane fit uses a normalized Gaussian per target and a ridge penalty
on its slopes. The intercept cannot move farther than `limit` from the
local weighted mean per channel. Only original donors contribute. A single
donor gives its constant value. Missing support preserves the input. The
prior constrains tone, not detailed patterns. Keep donors on the intended
surface and exclude unrelated objects and other holes. Cost grows with
the number of targets and the area searched per target.

## Compare detail across frames

Match the coordinate systems before comparing moments. Each integer offset
measures a separate direction and spacing. A difference of `scale` gives a
response of one half. Saturation limits the contribution of a strong edge.
Counts describe valid pairs in the pooling window. Use only sites with
enough support in **both** frames. A low moment error cannot establish
that individual marks stayed in place.

## Provenance and limits

VeriEdit svg_0199 B001 and B002 protected stationary rings and a segment
with different stroke widths. A moving droplet sequence used directional
edge weighting, local affine fits on a sparse lattice and bounded gradient
statistics. The public version fits directly at requested cells, clips the
donor radius and drops invalid pairs instead of wrapping across boundaries.
It includes no scene geometry, generator or sampler settings.

[Offline tests](../../../tests/test_reveal.py) cover stroke endpoints,
direction changes, missing support, bounded extrapolation and exclusions.
These checks establish numerical behavior only.
