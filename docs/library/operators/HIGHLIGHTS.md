# Check colored highlights

Use the [NumPy operators](highlights.py) on normalized RGB observations
with shape 3 × H × W. Choose numeric H × W weights in [0, 1] on the
current input. Establish the color space and exposure first. Neither
operator infers material or illumination.

## A channel is unexpectedly weak

The signed deficit is the smaller of the other two channels minus the
selected channel. For example, green can be weak relative to both red
and blue in a magenta fringe. A red highlight alone is insufficient.
Calibrate the margin on comparable material and inspect legitimate
colored reflections before using this signal as a constraint.

`channel_deficit_loss` computes the weighted mean of e + q e², where e
is the positive part of the deficit above the margin and q is the
nonnegative quadratic factor. The observation gradient splits a tie
equally between the comparison channels and uses zero at the hinge.
The last return value is the signed deficit before thresholding, with
zeros at excluded sites. Count only eligible sites and report the
denominator. A positive penalty can also occur on intended pigmentation.

## A light is too bright

`highlight_target` requests a reduction in the **arithmetic mean** of
the three channels above a floor. Multiply the excess by region weight,
strength and one minus the protection weight. Reduce all channels in
the same ratio. A black site remains black. A fully protected glint
remains unchanged. This operation preserves ratios in the supplied
RGB space. It cannot recover detail lost to clipping.

```python
import numpy as np
from docs.library.operators.highlights import channel_deficit_loss, highlight_target

rgb = np.array([[[.8, .9]], [[.3, .6]], [[.7, .4]]])
area = np.ones((1, 2))
cost, grad, deficit = channel_deficit_loss(rgb, area, channel=1,
                                           margin=.15, quadratic=.5)
assert cost > 0 and (deficit > .15).sum() == 1
np.testing.assert_allclose(grad.sum(axis=0), 0, atol=1e-12)
target, drop = highlight_target(rgb, area, floor=.3, strength=.5,
                                protected=[[1., 0.]])
assert drop[0, 0] == 0 and drop[0, 1] > 0
np.testing.assert_allclose(target.mean(axis=0) + drop, rgb.mean(axis=0))
```

## Evidence and limits

A droplet sequence motivated the channel check after a bright edge
changed color in motion. The public version supports any selected
channel and normalizes by region mass. An earlier lamp experiment
motivated the dimming target. This version replaces the scene masks
with explicit weights and handles zero mean separately. Use the target
inside an observation objective. Neither function edits a final image
or specifies how to update model features.

[Offline tests](../../../tests/test_highlights.py) include gradient
checks, ties, weak signals, channel order, soft masks and protected
glints. Inspect adjacent frames and the original input at native
resolution before judging a change.
