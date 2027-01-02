# Relighting checks

[Implementation](relighting.py) · [Tests](../../../tests/test_relighting.py) · [Aircraft lighting](AIRCRAFT.md)

Use finite C × H × W features from one current scene. The first two functions return changes you can inspect before applying them. Both take numeric H × W weights in [0, 1] and an optional boolean fixed mask. Fixed sites cannot donate or receive a change.

## Move a transition behind an additive marking

Take two weighted samples of the materials on either side of the transition. Estimate the fraction of the second material before and after the edit. The change is the difference of those fractions times the difference of the two material means, scaled by the region weight. Use clear endpoint samples without markings. A mark expressed as an additive residual stays in place at full strength. Equal material means produce no change. Opaque or partially transparent overlays need a different model, such as [move_behind_marks](overlay.py).

```python
import numpy as np
from docs.library.operators.relighting import (
    transition_delta, line_cast_residual, multiband_loss,
)

y, x = np.indices((8, 12))
old = x/11
new = np.clip(old-.2, 0, 1)
a = np.stack([old, 2*old, 1-old])
a[:, x == 6] += .15
region = (y > 0).astype(float)
delta, axis = transition_delta(a, (x == 0)*1., (x == 11)*1., old, new, region)
target = a+delta
assert np.all(delta[:, 0] == 0)

error = np.full_like(a, .1)
error[0, 3, 8] += .3
residual, vectors, supported = line_cast_residual(
    error, (x < 3)*1., region, direction="horizontal", ridge=.001, fixed=y == 0)
assert not supported[0] and supported[1:].all()
cost, gradient = multiband_loss(target, target+residual, region,
                               detail=1, chroma=.5, smooth=.2)
assert cost > 0 and np.all(gradient[:, 0] == 0)
```

## Suppress a shared cast along a line

Choose a horizontal row or vertical column direction. The weighted reference mean v is computed separately for each line. For a change d subtract v times (d · v) / (v · v + ridge), then apply the region weight. The returned vectors have shape lines × C. The positive ridge is in squared feature units. Larger values retain more of the original change. A line with no donors is unsupported and returns zero. A supported line whose reference mean cancels to zero passes the weighted change through. Keep unrelated materials out of the reference. A shared direction can also contain the intended signal.

## Check errors across scales

**multiband_loss** returns a weighted average over sites and channels plus its gradient with respect to the observed features. The cost includes the squared residual and three extra squared terms with nonnegative gains.

| Gain | Signal |
| --- | --- |
| detail | Residual minus its local 3 × 3 mean |
| chroma | Residual minus its mean across channels at each site |
| smooth | Local 5 × 5 mean of the residual |

Weights can exceed one. Each local mean renormalizes over supported neighbors within the image. Zero-weight sites have no influence and zero gradient. Excluding a thin strip does not prevent a window from reaching the other side. Measure separate surfaces independently. Trim negligible weights if the local support is numerically unstable. Channel deviations are a color proxy only for compatible channels.

## Origins

The transition follows SceneLift cockpit AM103, lines 131–159, preserving the magnitude of the measured sky-to-ground difference. The line projection follows hangar AK079, lines 267–273, using explicit normalization over spatial donors. The loss adapts a nighttime relighting objective with weighted neighborhoods and an analytic gradient. It omits the separate block power term. These are isolated numerical adaptations. The tests do not evaluate generated images.

