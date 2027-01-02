# Check local contrast, color bias and outline spacing

Use [diagnostics.py](diagnostics.py) to evaluate an observation within the current task. Define the region and the expected change first. Measure preserved details separately. For a sequence, compare both adjacent observations and a fixed baseline. A small change between neighbors can accumulate over time.

## Local structure

`opponent_features` takes normalized RGB in channels × height × width order. It returns five planes in this order.

| Plane | Measurement |
| --- | --- |
| 0 | Intensity, with weights 1/4, 1/2 and 1/4 for red, green and blue |
| 1 | Red minus green |
| 2 | Blue minus green |
| 3 | Intensity minus its local mean |
| 4 | Squared intensity |

The smoothing fraction blends each input with a weighted 3 × 3 mean. The second mean uses a square window with the supplied radius in cells. Numeric region weights in [0, 1] restrict both neighborhoods. Zero-weight cells return zero. At positive cells the measurements retain their scale. Trim negligible weights before use.

Compare plane 3 over a registered region to inspect loss of detail or excess contrast. Noise, misalignment and changing occlusion can all change this measurement. Inspect the original region before deciding what caused a change.

## Coherent color error

`color_bias_loss` compares a C × H × W observation with a reference field or a constant channel vector in the same units. It returns a scalar cost, its observation gradient and one signed mean error per channel. Positive bias means the observation exceeds the reference on average.

The cost sums the weighted mean squared error in each channel and adds strength times the sum of squared channel biases. A constant cast incurs a larger penalty than alternating errors of the same energy when strength is positive. Check the base error too. Opposite errors can cancel in the mean. Unlike a pointwise palette penalty, the bias term couples cells within each region. Evaluate different materials separately.

## Distance around an outline

`ellipse_arc` uses (x, y) coordinates with y increasing downwards. Give the center and positive horizontal and vertical radii of an axis-aligned ellipse. The function projects points radially and reports arc lengths clockwise from the top, plus the perimeter. To compare across the seam, take the smaller of the absolute arc difference and its complement around the perimeter.

The trapezoid table uses a positive multiple of four segments. Increase the count until the coordinates stabilize at the required accuracy. The center has no direction. Points along one ray share the same arc coordinate even at different radii. Check distance from the outline independently before measuring gaps.

## Example

```python
import numpy as np
from docs.library.operators.diagnostics import color_bias_loss, ellipse_arc, opponent_features

rgb = np.full((3, 8, 10), .4)
rgb[0, :, 4:6] += .2
region = np.ones((8, 10))
region[:, 0] = 0
features = opponent_features(rgb, region, smoothing=.2, radius=2)
assert features[3].max() > 0 and not features[:, :, 0].any()

cost, grad, bias = color_bias_loss([.4, .4, .4], rgb, region, strength=1)
assert cost > 0 and bias[0] > 0 and not grad[:, :, 0].any()

arc, perimeter = ellipse_arc([[5, 1], [9, 4]], [5, 4], [4, 3], segments=256)
assert np.allclose(arc, [0, perimeter/4])
```

## Provenance

The [archive catalog](../index.json) lists the three source revisions.

| Collection and revision | Historical operation | Adaptation |
| --- | --- | --- |
| c3-edit-full, c3_0095 B006, lines 253–261 | Intensity, opponent channels and local texture | Unscaled measurements with masked neighborhoods |
| paintbench-full, paint_0454 B002, lines 142–151 | Squared color error plus squared mean bias | Arbitrary reference fields, weights and analytic derivative |
| veriedit-full, svg_0217 B002, lines 193–197 | Arc-length lookup for an elliptical path | Caller-specified geometry, radial projection and numerical resolution |

[Offline tests](../../../tests/test_diagnostics.py) check channel order, support, gradients, quadrants and the arc seam. These functions do not establish a visual acceptance threshold or a model performance gain.

