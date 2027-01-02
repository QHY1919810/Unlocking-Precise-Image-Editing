# Checking a local feature update

[NumPy reference code](neighborhoods.py) for operators with a known finite
receptive field. It also includes a detector for bright and dark detail.

## When a crop is valid

Use the **total** dependency radius of a deterministic, shape-preserving
operator. For example, two consecutive centered three-by-three filters at
unit stride require a radius of two. Use the same padding at the true image
boundary. This construction assumes no wraparound, spatial normalization,
global attention, changing conditions or crop-dependent coordinates.
A clean boundary cannot prove those assumptions. Verify them separately.

1. Establish that the previous output belongs to the matching input and
   operator. Mark every changed input cell, across all channels.
2. Use `local_window` to cover the affected cells, a one-cell check border
   and enough input context for the border. Bounds are rounded outward
   to the specified row and column multiples. Both returned masks are
   relative to the crop. Skip the crop for an empty mask.
3. Run the operator on the crop. Pass the result to `checked_refresh`.
   Only affected cells may change. Every fully supported unchanged cell,
   including gaps between disconnected regions, must agree exactly.
   Recompute the full output when the function returns `None`. Invalid
   shapes or settings raise an exception.

```python
import numpy as np
from docs.library.operators.neighborhoods import local_window, checked_refresh, axial_peaks

def cross(a):
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    return (a + p[:, :-2, 1:-1] + p[:, 2:, 1:-1]
            + p[:, 1:-1, :-2] + p[:, 1:-1, 2:]) / 5

before = np.zeros((2, 20, 24))
after = before.copy()
after[0, 4:7, 8:11] = 1
changed = (before != after).any(axis=0)
opts = dict(radius=1, alignment=(2, 4))
crop, affected, check = local_window(changed, **opts)
local = cross(after[(slice(None),) + crop]) if affected.size else None
result = checked_refresh(cross(before), local, changed, **opts)
if result is None:
    result = cross(after)
np.testing.assert_array_equal(result, cross(after))

bright, dark, valid = axial_peaks(after[0], threshold=.3, sharpness=8)
```

## Detail diagnostic

`axial_peaks` uses the weaker of the two axial second differences for each
polarity. An isolated bright point can score highly on both axes while a
long straight ridge scores weakly along its length. Scores are smooth
responses, not counts. Thresholds depend on the feature scale. Compare
only valid cells. Excluding a site invalidates the center and the four
crosses that would have used it. No opposite edge contributes.

## Origin and limits

VeriEdit ppt_0279 B001 used bounded context around a local gradient
calculation. A separate droplet sequence used a window with a boundary
check for a local decoder prefix and two-axis detail responses. The
public update requires exact agreement. It omits the sequence's
approximate low-precision calibration and any model-specific code.
Estimate cost separately, including discarded work and full retries.
[Offline tests](../../../tests/test_neighborhoods.py) cover edges,
disconnected changes, failed checks, polarity and protection.
