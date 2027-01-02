# Visibility and local feature updates

[NumPy operators](tracking.py) for a moving object, local optimizer history
and directional feature correction. These operations are independent.
The example uses synthetic masks and features.

## Track what becomes visible

`contact_masks` uses a body behind a foreground layer. Supply the two masks
on each frame plus a forward displacement at each source cell. The first
two outputs mark background exposure and coverage on the stationary grid.
The last two refer to **source** body cells that move behind the new
foreground or leave the frame. A change of layer order can occur without
any background change. For a moving camera, register the background first.

```python
import numpy as np
from docs.library.operators.tracking import contact_masks, seed_moments, steer_features

y, x = np.indices((8, 12))
body = (x >= 2) & (x < 7)
moved = (x >= 3) & (x < 8)
front = (x == 6) & (y < 4)
flow = np.stack([np.ones_like(x), np.zeros_like(x)], axis=-1)
reveal, cover, blocked, outside = contact_masks(body, front, moved, front, flow)
assert reveal.sum() == 8 and blocked.sum() == 4

# Map visible source sites to destinations without periodic wrap.
trusted = np.zeros_like(body)
trusted[:, 1:] = (body & ~front & ~blocked & ~outside)[:, :-1]
trusted &= moved & ~front
g = np.stack([x + 1., y + 1.])
m, v, used = seed_moments(g, g*g, np.full(x.shape, 6), g, trusted,
                          shift=(1, 0), age=(2, 12), cosine_min=.4,
                          ratio=(.1, 10), gain=.2, decay=.7)
assert not used[:, 0].any()
adjusted, supported = steer_features(g, x*0. + .3, .2*moved, fixed=front)
assert np.array_equal(adjusted[:, front], g[:, front])
```

## Decide whether history is usable

Only pass moments from the accepted predecessor after checking lineage,
optimizer convention, shape and state integrity. Otherwise initialize
from zero. The shift is a single integer displacement in grid cells.
Supply a conservative destination mask, excluding disocclusions, motion
boundaries and uncertain correspondences. Off-grid history is discarded.

The gate compares the current gradient with the shifted first moment using
cosine similarity. It checks the ratio of mean second moment to current
mean squared gradient. Both ratio limits and the minimum cosine are strict.
The step interval is inclusive. Accepted first moments are bounded by
the current absolute gradient, second moments by twice its square.
Both are scaled by `gain * (1 - decay**steps)`. This initializes state
for a normal update. It does not eliminate an iteration.

## Correct a directional feature

`steer_features` samples one column on each side using a local slope,
blends toward their mean and restores the original channel-vector norm.
Use slopes measured on the feature grid. Fixed cells cannot contribute,
and the remaining bilinear taps are renormalized. Missing sides, a zero
source norm or near cancellation leave the original vector unchanged.
Inspect the usable mask. The operator does not infer line directions.

## Origin and verification

The visibility logic comes from a sphere passing a moving hand. This
version separates off-frame motion from occlusion and omits any special
contour expansion. The moment gate comes from tracking the interior of
a moving droplet. It supports two axes and avoids periodic shifts. The
directional correction generalizes the slanted facade update from
SceneLift helicopter AN169. Its separate panel contrast adjustment is
outside this function.

[Offline tests](../../../tests/test_tracking.py) cover foreground priority,
frame boundaries, stale history, conflicting gradients, occluded samples
and vector cancellation. No model quality or timing claim is implied.
