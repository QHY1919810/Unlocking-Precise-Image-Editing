# Moving a background behind fixed markings

A gauge can have a rotating horizon and a stationary indicator. Sampling the whole face moves the indicator too. Freezing the indicator alone can leave a second copy on the moving face. [overlay.py](overlay.py) separates those two operations. It works on feature arrays from one scene.

## Choose the available information

* With just a mask, [sample_visible](FLIGHT.md) can discard hidden source neighbors. Inspect the support mask for holes. This is a useful starting point for an opaque frame.
* With an estimate of the hidden field, `move_behind_marks` can reveal the background at the transported copy and change the visible fraction underneath a translucent mark at its original location.
* With a known transition between two nearly uniform fields, `fit_transition` estimates the field from unmarked reference samples. Use a separate estimate for textured scenes. A good geometric fit alone cannot establish reliable colors.

## A stationary index over a tilted boundary

Run from the repository root with NumPy installed. The example creates two feature channels. The hidden field is known here so the result can be checked independently.

```python
import numpy as np
from docs.library.operators.overlay import fit_transition, move_behind_marks

y, x = np.indices((15, 21), dtype=float)
t = np.clip((y - 5) / 4, 0, 1)
field = np.stack((1 - t, t))
alpha = np.where((y == 7) & (abs(x - 10) <= 4), 1., 0.)
alpha[8, 8:13] = .4
observed = (1 - alpha)*field + alpha*2
estimate = fit_transition(observed, t, alpha == 0, min_spread=.1)

# Use inverse coordinates to change the apparent slope of the boundary.
v = y + .25*(x - 10) + 2
grid = np.stack((x, v), axis=-1)
out, support = move_behind_marks(observed, grid, estimate, alpha,
                                 region=np.ones_like(t))
assert np.array_equal(out[:, ~support], observed[:, ~support])
# Integer vertical offset in the middle column reveals the original field.
assert np.allclose(out[:, 5, 10], field[:, 7, 10])
assert np.allclose(out[:, 8, 10], .6*field[:, 10, 10] + .4*2)
```

## What each operator assumes

**Transition fit.** Supply features in C × H × W order, a spatial fraction in [0, 1] and a spatial reference weight in [0, 1]. Each channel gets a weighted least-squares fit of an intercept and a slope against the fraction. With binary fractions these endpoints equal the two weighted means. Intermediate fractions allow partially mixed samples. Exclude all markings, padding and other objects from the reference. A low weighted standard deviation of the fraction makes the endpoints ambiguous. Set `min_spread` in fraction units. The fit rejects insufficient spread and empty references.

Hold out some visible strips and compare their predicted and actual values. Poor predictions on a patterned or curved surface are a reason to withhold the estimate, even when the spread check passes. The fit can extrapolate outside the sampled feature range.

**Transport.** At each location let `A` be the observed feature, `B` the estimated clean background and `a` the stationary opacity. At uncovered sites the operator uses the observed feature as the clean background. It computes

```text
output = A + region * (1 - a) * (sample(B, grid) - B)
```

This update assumes a stationary foreground contribution and linear blending in the feature representation. The grid has shape H × W × 2 with source (x, y) coordinates in grid units for each destination. Use the same scale for all maps. A zero destination weight or full opacity leaves the original values unchanged. A nonzero opacity requires a clean field estimate even at a partially visible edge.

Set `known` to false where the covered background is unreliable. If any contributing bilinear tap needs an unknown estimate, the update is skipped. The same applies to unknown background beneath a partially covered destination. Mark invalid projections with `front=False` at those locations. Inspect the returned boolean support. Unsupported locations keep their original features. This may leave stale background in place. Verify both the stationary mark and the location where a displaced copy would otherwise appear.

## Provenance and tests

The cockpit experiment [AM103](../../../inference/scenes/cockpit/AM103/program.py#L131-L160) used two reference bands, a local approximation of the horizon and a fixed indicator correction. The NumPy adaptation generalizes this to a weighted transition fit, explicit opacity, arbitrary inverse grids and validity checks. The [instrument calibration](../../../inference/scenes/cockpit/AM103/program.py#L161-L169) and denoising schedule remain specific to that experiment.

Run `python -m unittest discover -s tests -p test_overlay.py -v`. Tests cover fractional motion, opaque and translucent coverage, missing background, edge support and a textured counterexample. They check feature arithmetic. Model performance requires a separate experiment.
