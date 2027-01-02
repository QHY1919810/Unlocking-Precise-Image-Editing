# Localized corrections and motion checks

[NumPy implementation](localization.py) · [Offline checks](../../../tests/test_localization.py) · [Related aircraft methods](AIRCRAFT.md)

Use aligned C × H × W features from the current scene. Define the sample that measures a change separately from the region where you want a correction. Both are numeric H × W weights in [0, 1]. Fixed sites participate in neither measurement nor correction.

## Limit spill from a strong local change

```python
import numpy as np
from docs.library.operators.localization import polygon_coverage, spill_delta

y, x = np.indices((12, 16))
core = (x < 4).astype(float)
locked = y == 5
target = polygon_coverage(x, y, [(6, 2), (13, 1), (12, 9), (8, 10)],
                          width=2, fixed=locked)
change = np.stack([core+.6*target, np.zeros_like(core)])
delta, fraction, axis = spill_delta(change, core, target, allowance=.2,
                                   limit=.3, floor=.01, fixed=locked)
assert fraction.max() <= .3 and not delta[:, locked].any()
adjusted = change+delta
```

**spill_delta** measures the sample mean v and projects each change onto v. Divide the dot product by the larger of v · v and the positive floor in squared feature units. Subtract the allowance from that coefficient, clip to [0, limit] and multiply by the region weight. The correction is the negative of that fraction times v. The allowance preserves a small response in the sampled direction. Opposite and perpendicular components pass through. Large coefficients can remain after the cap. A sample contaminated by the intended edit can suppress it too.

**anchored_residual** subtracts a sample mean from the initial residual of a refinement sequence. Pass the same initial array, sample and protection mask at later iterations. The componentwise limit applies to the current residual minus this frozen mean, before spatial weighting. The returned field has the sign of that difference. Re-estimate if the coordinate frame or material changes. A fixed bias does not remove drift that develops later.

## Define the affected region

**polygon_coverage** uses one simple closed contour on arbitrary xy coordinate fields. Pass ordered vertices and optionally repeat the first vertex at the end. Distances are Euclidean distances to finite segments. Interior is determined by crossing parity. The weight is the boundary level plus signed distance divided by the full ramp width, clipped to [0, 1]. Distance is positive inside. The fixed mask overrides the result. This measures a soft transition at sample centers. It does not integrate pixel area or validate self-intersections.

If the edited surface reaches a canvas edge, check the final combined weights there. A polygon can have full coverage at the last row and still leave a visible remnant when multiplied by a taper that fades toward every crop boundary. Apply overlap tapers only where another crop supplies the missing weight.

## Check motion after registration

**midpoint_residual** measures change plus the dot product of forward displacement with the spatial gradient of the two-frame average. Positive displacements point right and down. Missing neighbors repeat the center in the centered difference. Optional damping adds the average frame's deviation from its local 3 × 3 mean. Excluded samples contribute to neither term and get zero residual. Omit them from any score denominator too. Pass zero damping when measuring pure transport error.

Use this first-order approximation for small motion on smooth surfaces after compensating large motion. A wrong displacement on a flat patch can still have low error. Review thin edges, occlusions and landmarks separately. Damping can raise the residual even on an unchanged textured surface.

## Provenance

* SceneLift helicopter AN182, lines 867–879, measures spill onto a nearby contact region. Compared with [sampled_drift](residuals.py), this variant adds an allowance and uses a denominator floor for weak samples.
* SceneLift hangar AK079, lines 239–242, holds a reference bias across later updates.
* The polygon primitive was isolated from a rejected edit with an additional edge taper. The distance field was tested separately from the full edit.
* The midpoint diagnostic generalizes a local motion check. It assumes a common registered grid and omits the original decoder offset.

The tests check numerical behavior and failure cases. They do not demonstrate generative quality gains.

