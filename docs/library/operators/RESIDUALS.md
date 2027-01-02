# Contour errors, color drift and new detail

Use [residuals.py](residuals.py) to inspect or adjust an intermediate feature estimate. Choose controls from the **current scene**. Each feature array has shape channels × height × width. Each mask is a numeric height × width array with weights in [0, 1]. Set zero region weights at protected positions. Use finite values at typical feature scales.

## Choose a control

| Observation | Control | What to measure |
| --- | --- | --- |
| A contour has shifted in tone while the overall exposure is right | Add `balanced_contour(estimate - reference, region, contour, limit=...)` to the estimate | Check contour error, the channel sums and any change elsewhere in the region |
| A nearby sample shows a cast that has leaked into a protected material | Add `sampled_drift(estimate - reference, region, sample, max_fraction=..., min_norm=...)` | Check drift along the sampled direction and preservation perpendicular to it |
| Detail has appeared near a feature that should stay aligned | Inspect `novel_detail(reference, estimate, region, radius=..., min_norm=..., limit=...)` | Check the registration first, then decide whether the new component is wanted |

These controls operate in feature units. The first two return signed corrections. The third returns a measured component. Subtract a fraction of that component only if the change is unwanted. A scheduler can require a different sign and scale when converting a feature change to a velocity change.

## Small example

```python
import numpy as np
from docs.library.operators.residuals import balanced_contour, novel_detail, sampled_drift

y, x = np.indices((7, 12))
reference = np.stack([x % 2, y % 2, 0*x]).astype(float)
region = (x > 2).astype(float)
sample = (x < 2).astype(float)
edge = (x == 7).astype(float)
estimate = reference.copy()
estimate[2] += .1 + .2*edge
change = estimate-reference
balance = balanced_contour(change, region, edge, limit=.15)
cast = sampled_drift(change, region, sample, max_fraction=1, min_norm=.01)
detail = novel_detail(reference, estimate, region, radius=1, min_norm=.01, limit=.2)
assert np.allclose(balance.sum(axis=(1, 2)), 0)
assert np.allclose(cast[2], -.1*region)
assert detail.any()
for field in (balance, cast, detail):
    assert not field[:, region == 0].any()
```

## Selection and failure modes

**Balanced contour.** Subtract the region's weighted mean change, clip each channel and select the contour. Subtract the weighted mean again before applying coverage. The sum of each output channel is zero up to rounding, including with soft masks. A shared scale keeps the absolute correction at each position below or equal to its region weight times `limit`. The compensation can affect the entire region. Leave enough room around the contour and exclude protected features from the region itself.

**Sampled drift.** The weighted mean change in the sample sets both direction and scale. The correction cancels only positive projections, up to `max_fraction` times the sample norm, scaled by region coverage. The sample can be outside the correction region. A weak mean at or below `min_norm` gives zero. An empty sample raises an error. Check that the sample represents the unwanted change. A contaminated sample can remove an intended color.

**Novel detail.** Subtract weighted box means from the reference and the change. At each cell remove the part of the fine change parallel to the fine reference. Weak reference detail at or below `min_norm` yields zero. The radius is in cells. Trim tiny weights as described in [local contrast](BANDS.md). The Euclidean cap `limit` preserves orthogonality. A shifted reference can trigger this signal even without a new feature. Flat areas and single-channel inputs provide no reliable perpendicular cue.

## Source and scope

The rules come from the scenes collection. [Park AH103](../../../inference/scenes/park/AH103/program.py#L459-L469) supplies the double centering. [Wave AO117](../../../inference/scenes/wave/AO117/program.py#L218-L233) supplies the one-sided patch projection. [Station AJ107](../../../inference/scenes/station/AJ107/program.py#L373-L387) supplies the perpendicular detail component. The general functions add a bound after centering, skip weak directions and use masked smoothing with a vector cap for detail. Original coordinates, schedules and model calls are omitted.

[Offline tests](../../../tests/test_residuals.py) check numerical behavior and protected areas. Image quality and model gains require separate review.

