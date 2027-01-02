# Calibrate color changes on the current input

[chromatic.py](chromatic.py) provides NumPy measurements for channel-first
arrays. Use aligned grids and numeric H × W region weights in [0, 1].
Choose endpoints, directions and support from the current scene. Measure
preservation on separate samples and inspect the final result.

## Measure a two-color mixture

`palette_coordinate(features, background, foreground, min_distance=...)`
uses a C-vector for each endpoint. Position is the scalar projection of
the displacement from the background onto the foreground difference,
divided by the length of that difference. An exact mixture has position
zero at the background and one at the foreground.

The outputs are raw position, a smooth weight and distance to the color
line. The weight is t²(3−2t) for position t clipped to [0, 1]. Keep the
raw position to catch overshoot. Check the perpendicular distance too.
An unrelated color can have exactly the right position. Set a positive
minimum endpoint distance in the same units as the features.

## Map color changes into another feature space

`fit_color_response(colors, features, region, ridge=..., min_spread=...)`
fits one linear map on paired locations. It centers both fields by their
weighted means and minimizes weighted mean squared vector error plus
ridge times the sum of squared matrix entries. Weights sum to one.
When adapting a penalty from a sum of errors, divide it by the original
sample mass. Both tuning parameters must be positive.

The first output has one row per feature channel and one column per color
channel. Multiply it by a color **difference**. The second output contains
the singular values of the centered color samples after scaling each by
the square root of its normalized weight. The smallest must reach
min_spread. A gray patch may be large yet unable to calibrate independent
color axes. Check predictions on held-out areas before relying on a fit.
A local linear relationship can break under new lighting or saturation.

## Separate tint from brightness

`tint_projection(change, region, light, tints, radius=..., min_density=...)`
takes a C-vector for brightness and K independent tint vectors as rows.
It removes the brightness direction from the tint span, then projects a
local average onto the remaining subspace. Radius is a nonnegative integer.
The square window shrinks at image edges. The local numerator averages
change times weight, and the denominator is mean weight floored by
min_density in (0, 1]. Output is weighted again at the center cell.

The function returns this component and the local density before flooring.
Sparse support attenuates the response. Orthogonality holds for the supplied
light vector. It cannot guarantee unchanged perceived brightness. Nearly
dependent normalized directions are rejected at a smallest singular value
below 1e-8.

## Change one accent while measuring other components

`accent_loss(reference, observed, shift, region, axes=..., weights=...)`
compares changes along a matrix of independent row vectors. Supply a
signed H × W shift on the first axis. All other rows request zero shift.
A positive weight per row multiplies its region-weighted mean squared
error. The function returns their sum and its observation gradient.
Row scales are preserved. With fewer rows than channels, changes in the
null space are invisible. For spatial structure, separately check
[directed edges](CALIBRATION.md).

```python
import numpy as np
from docs.library.operators.chromatic import accent_loss, palette_coordinate

x = np.array([[[0., .25, 1.]], [[1., .75, 0.]]])
u, weight, off_axis = palette_coordinate(x, [0, 1], [1, 0], min_distance=.1)
region = np.ones_like(u)
shift = .2*weight
change = np.array([.5, -.5])[:, None, None]*shift
cost, grad = accent_loss(x, x+change, shift, region,
                         axes=[[1, -1], [1, 1]], weights=[1., 2.])
assert cost < 1e-24 and np.max(off_axis) < 1e-12
assert grad.shape == x.shape
```

The two-color projection adapts PaintBench `paint_0457` B001, lines
102–106 and 129–132. The response fit adapts C³-Edit `c3_0083` B016,
lines 130–137. The accent term generalizes VeriEdit `web_0308` B002,
lines 140–146 and 165–172. See the [archive catalog](../index.json).
The tint projection adapts [cockpit AM103 tone axes](../../../inference/scenes/cockpit/AM103/program.py#L237-L250)
and [local tone control](../../../inference/scenes/cockpit/AM103/program.py#L463-L471).
[Offline tests](../../../tests/test_chromatic.py) check numerical behavior,
rank failures, masking and derivatives. They do not measure editing quality.

