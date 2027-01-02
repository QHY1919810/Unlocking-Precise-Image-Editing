# Border sampling and local profiles

[NumPy implementation](sampling.py) · [Offline tests](../../../tests/test_sampling.py) · [Viewpoint grids](FLIGHT.md)

When rotating a cockpit view, mark the fixed frame at the destination and mask any source struts that could bleed into the new view. Inspect support separately from appearance. The following small example compares features against the original only on usable sites.

```python
import numpy as np
from docs.library.operators.sampling import sample_border, section_profile, robust_loss

y, x = np.indices((10, 14))
a = np.stack([x, y, x*y]).astype(float)
grid = np.stack([x-.4, y+.3], axis=-1)
moved, usable = sample_border(a, grid, mode="cubic", fixed=(x == 0), occluded=(x == 6))
assert not usable[:, 0].any() and not usable[:, 7].any()
cost, gradient = robust_loss(a, moved, usable.astype(float), scale=1, quadratic=0)
assert cost > 0 and np.all(gradient[:, ~usable] == 0)

profile, table, counts = section_profile(a, y, x < 5, [1, 4, 7],
                                         y-.5, width=.75, minimum=3)
assert profile.shape == a.shape and counts.min() == 5
```

## Choose the sampling rule

* Supply finite C × H × W features and an H × W × 2 inverse grid of **pixel-center** xy coordinates, with the first center at (0, 0). For an align-corners-false normalized horizontal coordinate u, use (u + 1) × W / 2 − 0.5. Apply the same conversion vertically with H.
* Linear mode uses four taps. Cubic mode uses sixteen with Keys coefficient −0.75. Each index outside the image repeats the nearest edge. Cubic weights can be negative and can produce overshoot even just outside the grid. Inspect ringing along thin, high-contrast lines. Replication gives no information about newly exposed content.
* A fixed destination or a hidden donor with any nonzero weight rejects the entire stencil and retains the original destination value. Both masks are boolean. Usability includes replicated borders. To exclude out-of-frame centers, add them to the fixed mask. For partial bilinear support with renormalization see [sample_visible](flight.py).

## Estimate and check a profile

Use a scalar coordinate per site, such as distance from a rim. Pass a boolean donor mask on one continuous surface. For each strictly increasing knot, select sites closer than the specified half-width. The channel medians form a C × K table. The operator reports counts and linearly interpolates at each query, holding endpoints outside the knot range. Overlapping neighborhoods can reuse donors. Any knot with fewer than the requested minimum raises an error. Fit separate profiles on opposite sides of a depth boundary.

For residual d, the cost is hypot(d, scale) − scale + quadratic × d². The positive scale has the same units as d. With zero quadratic coefficient, large errors have bounded influence. A positive coefficient restores sensitivity to large misses. The result averages over channels and normalized spatial weights in [0, 1]. The gradient is with respect to observed features. Use separate weights for edit and preservation checks. Check individual peaks too, since a low average can hide a local defect.

## Provenance

The cubic sampler adapts SceneLift helicopter AN182 and cockpit AM103. The linear branch follows C³-Edit `c3_0080` B016. The strict occlusion check is an added safeguard. The profile generalizes a local rim measurement. The loss adapts the scalar penalty from VeriEdit `web_0187` B001, with explicit normalization and adjustable units. These are numerical tools. Their offline checks do not measure generative quality.

