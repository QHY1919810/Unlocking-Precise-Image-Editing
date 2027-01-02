# Measure local errors and their derivatives

[objectives.py](objectives.py) evaluates observations from the current scene. Each function returns a scalar loss and its derivative with respect to the observed array. The derivative has the shape of that array. A model that produces the observation needs its own chain rule to propagate this signal. No function runs a model or changes its input.

Use finite, normally scaled data and numeric H × W destination weights in [0, 1]. At least one cell must have positive weight. All losses average over the compared weight. For multichannel data, squared differences are summed over channels. Measure the requested change and preservation in separate regions.

## Try a displacement, a color change and a ramp

```python
import numpy as np
from docs.library.operators.objectives import shift_loss, palette_loss, ramp_loss

y, x = np.indices((6, 9))
mask = np.ones_like(x, dtype=float)
reference = ((x+y) % 3 == 0).astype(float)[None]
observed = np.roll(reference, 1, axis=2)
loss, grad, coverage = shift_loss(reference, observed, mask, dx=1)
assert loss == 0 and np.isclose(coverage, 8/9)

cost, grad = palette_loss(reference, reference+.02, mask,
                          radius=.05, strength=.1, saturated=True)
assert cost > 0 and not grad[reference == 1].any()

u = (x+y)/13
tone = .1 + .7*u + .02
loss, grad, terms = ramp_loss(tone, u, mask, intercept=.1, slope=.7)
assert np.isclose(loss, terms["level"]) and np.isclose(loss, .02**2)
```

## What the numbers mean

**Displaced features.** Pass matching C × H × W arrays. Positive dx moves a feature right, positive dy moves it down. Supply a single horizontal shift or one per destination row. The vertical shift must be an integer. Each destination samples the reference at (x − dx, y − dy). Exclude any destination lacking full source support. The third return value is the fraction of requested weight that remains. No overlap raises an error.

Review coverage alongside the loss. A zero loss can hide a damaged edge outside the overlap. Use a separate check for the newly exposed area. A zero destination weight blocks its own contribution. Other destinations may still read the corresponding source cell.

For fractional dx the function averages the two **squared errors**. Two distinct reference taps can yield a positive minimum even at their weighted mean, where the derivative is zero. The loss includes the weighted variance of the taps. Account for this when comparing shifts.

**Palette.** Use a reference in [0, 1] and a matching observation in the same units. At each cell, start with the squared length of the channel error. For a full-weight cell add strength times the difference between the smoothed length and the radius. The smoothed length is the hypotenuse of the error length and the positive radius. Fractional weights apply only the weighted squared term. Set strength to zero to recover squared error throughout.

With saturation enabled, an observed value above one incurs no error on a reference channel exactly equal to one. Leave this option off if clipping or overshoot matters. Use a separate measurement for boundary accuracy.

**Tone ramp.** Provide a scalar H × W field and a coordinate of the same shape. Project positions onto the desired axis to construct that coordinate. The desired level is intercept plus slope times coordinate. The third result separates the mean squared error into squared mean offset, slope mismatch scaled by coordinate variance, and variation left after fitting a line. All three use squared tone units. The region must span distinct coordinates. A narrow span gives weak evidence about slope.

## Origin and checks

Look up these programs in the [archive catalog](../index.json).

| Collection and revision | Historical calculation | Generalization |
| --- | --- | --- |
| veriedit-strict-001, svg_0188 B003, lines 135–155 | Weighted comparisons across integer displacements | Per-cell fractional costs with explicit overlap reporting |
| paintbench-pilot, paint_0017 B001, lines 138–157 | Read-only correspondence along displaced rows | Caller-supplied shifts with no fixed crop |
| veriedit-strict-001, svg_0275 B003, lines 105–123 | Smooth penalty on fully trusted colors | Explicit strength, radius and saturation policy |
| paintbench-pilot, paint_0002 B002, lines 80–104 | Projected coordinate moments | Weighted scalar ramp with an error breakdown |

The general functions omit historical quantization biases, task schedules, optimizers and coordinates. [Offline tests](../../../tests/test_objectives.py) cover derivatives, coverage, saturation and the ramp decomposition. A lower diagnostic loss does not establish image quality or a benchmark gain.

