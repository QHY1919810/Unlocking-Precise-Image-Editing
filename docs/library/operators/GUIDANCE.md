# Detail shared by two guidance fields

A material cue and an edge cue can both reinforce the same contour.
The [NumPy functions](guidance.py) measure agreement between successive
predictions and estimate the part of one signal that follows another.
They take aligned C × H × W fields and numeric H × W weights in [0, 1].
Set protected and unreliable sites to zero. A clipped 3 × 3 neighborhood
uses the weights of its available sites, including the center.

## Check comparability first

Use `drift_trust` on predictions of the same quantity in compatible
units. The local mean of channel-averaged squared differences is D.
The response is 1 / (1 + scale × D) at eligible sites. Choose a
positive scale in inverse squared feature units. When no comparable
previous prediction exists, skip the transfer. Agreement can be high
even when both predictions are wrong.

## Measure shared detail

For detail A and guide B, `shared_detail` fits a scalar slope through
the origin in each neighborhood. The numerator is the weighted mean
of the channel dot product A · B. The denominator is the weighted mean
of B · B plus a positive ridge. Clip the result to [0, limit]. The
first return value is the guide multiplied by that coefficient and
the center weight. The second return value is the coefficient before
weighting. Both are zero at excluded sites.

```python
import numpy as np
from docs.library.operators.guidance import drift_trust, shared_detail

y, x = np.indices((6, 9))
region = (x > 1).astype(float)
guide = np.stack([x % 2, y % 2]).astype(float)
prior = guide.copy()
prior[:, 3, 4] += 1
trust = drift_trust(prior, guide, region, scale=2)
shared, beta = shared_detail(.4*guide, guide, region, ridge=.1, limit=.5)
assert trust[3, 4] < trust[3, 7]
assert np.all(beta <= .5) and not shared[:, :, :2].any()
```

Check the shared component before subtracting any of it. The guide
can contain desired structure. A local fit can overcorrect a weak site
next to a strong edge. The coefficient cap bounds the multiplier, not
the absolute change. Inspect residuals at the original scale. Separate
incompatible materials before fitting and recalibrate the ridge when
the number or scale of channels changes.

## Evidence

The SceneLift helicopter program AN175 used local disagreement to
attenuate a carried prediction and a positive regression to reduce
overlap between material and edge cues. Its record includes a zero
initial correction followed by active updates. This adaptation uses
explicit support weights in both measurements and leaves scheduling
and application to the caller. [Offline tests](../../../tests/test_guidance.py)
cover padding, cross-channel fits, weak or opposing guides, soft weights
and protected sites. No gain in model quality or speed has been isolated.
