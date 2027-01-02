# Material selection, edge structure and regional tone

The [NumPy functions](calibration.py) use finite, aligned C × H × W
arrays. Choose comparable units and recalibrate on the current input.
The functions return measurements, weights or gradients. They do not
write pixels, select a trial or run a model.

## Select matching material in both views

`material_gate(reference, observed, region, center=..., scale=...)`
expects an H × W array of weights in [0, 1], one center value per channel
and a positive scalar scale. The score at each cell is

    region * exp(-(A + B) / (2 * scale**2))

A and B are the mean squared distances across channels from the reference
and observation to the same material center. A match on only one side
reduces support. Zero weights remain zero. A large scale admits unrelated
materials. A small scale can suppress an intended change. Identical tones
on different objects still need a spatial exclusion mask. This check
assumes a common coordinate frame and feature scale.

## Compare directed edges after a channel change

`edge_loss(reference, observed, region, order=...)` compares the signed
first differences of observed channel i against reference channel order[i].
Supply a permutation of the reference channels. For each axis it averages
squared errors over channels and edges, weighted by the smaller endpoint
weight. It adds the supported axes. At least one adjacent pair must have
positive weight. Zero-weight cells break connections, including at holes.

The result is a cost and its gradient with respect to the observation.
Opposite edge polarities do not match. A constant tone offset within a
connected component is invisible. Thin disconnected features may have no
measured edges. Pair this check with a separate tone or preservation test.

## Balance flat fills of different sizes

`grouped_tone_loss(observed, labels, targets, weights, absolute=..., bias=...)`
uses integer H × W labels. Label −1 excludes a cell. Every group from 0
to K−1 must occur. Give a K × C target table and K positive weights.
For each group and channel, let d be observed minus target. Its term is

    weight * (mean(d**2) + absolute * mean(abs(d)) + bias * mean(d)**2)

Use nonnegative coefficients. The function sums the terms and returns
the cost and observation gradient, taking a zero subgradient of abs at
zero. Equal weights give a small mark and a large field equal influence
for identical error distributions. Inspect small regions for outliers.
Keep target and preservation scores separate when reporting a result.
A flat target can erase wanted texture.

## Example

```python
import numpy as np
from docs.library.operators.calibration import edge_loss, grouped_tone_loss, material_gate

ref = np.array([[[0., 0., 1., 1.]], [[1., 1., 0., 0.]]])
obs = ref[::-1] + .1
support = np.array([[1., 1., 0., 1.]])
gate = material_gate(ref[::-1], obs, support, center=[1, 0], scale=.25)
edge, _ = edge_loss(ref, obs, support, order=[1, 0])
tone, grad = grouped_tone_loss(obs, [[0, 0, -1, 1]], [[1, 0], [0, 1]],
                               [1, 1], absolute=.2, bias=.5)
assert gate[0, 0] > gate[0, 3] and gate[0, 2] == 0
assert edge == 0 and tone > 0 and np.all(grad[:, 0, 2] == 0)
```

The material gate adapts C³-Edit `c3_0035` B006. The edge term isolates
one part of calibration in `c3_0067` B016 with explicit endpoint weights
and channel averaging. The grouped objective generalizes PaintBench
`paint_0114` B001 to an arbitrary number of groups. All three omit
scene geometry, schedules and model execution. [Offline tests](../../../tests/test_calibration.py)
check numerical behavior, ambiguous matches and exclusions. No model
improvement is implied.

