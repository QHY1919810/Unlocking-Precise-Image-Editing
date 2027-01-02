# Keep a narrow gap legible

A thin opening can disappear while average sign brightness stays correct.
Select a small patch inside the opening and a second patch on the stroke.
Use the brighter side first. Remeasure polarity and scale on the current
input. For a bright stroke on dark material, put the stroke first.

[separation_loss](separation.py) takes a finite H × W tone plane in
[-1, 1] and two numeric K × H × W mask stacks in [0, 1]. Each comparison
has a margin in [0, 2] and a nonnegative weight. Use small local crops.
Memory grows with the number of comparisons times the crop area.

```python
import numpy as np
from docs.library.operators.separation import separation_loss

tone = np.array([[.9, .6, .5, .6]])
bright = np.array([[[1., 1., 0., 0.]], [[0., 0., 0., 1.]]])
dark = np.array([[[0., 0., 1., 0.]], [[0., 0., 1., 0.]]])
fixed = np.array([[True, False, False, False]])
cost, grad, gaps = separation_loss(
    tone, bright, dark, margins=[.2, .15], weights=[1., 2.], protected=fixed)
np.testing.assert_allclose(gaps, [.1, .1])
np.testing.assert_allclose(cost, .015)
np.testing.assert_allclose(grad, [[0., -.2, .4, -.2]])
```

The optional boolean H × W protection mask removes cells from both
measurements before each weighted mean is normalized. Each pair needs
two nonempty disjoint sides, even when its cost weight is zero. Pairs
may share cells. For each signed gap g, the cost contribution is
weight × max(margin − g, 0)². Contributions add without averaging.
A satisfied pair has zero derivative. Repeating a pair doubles its
contribution. The derivative is with respect to the observed plane.
A decoder or an optimizer can still spread changes into protected areas.

## When to stop

Check individual gaps as well as the total. Inspect the whole string,
counters, joins, neighboring marks and protected areas at native size
and enlarged. Re-register after motion or a change of scale. Reject
unreliable masks, conflicting targets and wrong characters even when
the loss is zero. A reflection or edge halo can satisfy a comparison.

## Evidence

Earlier lettering experiments logged signed contrasts and squared
shortfalls. Reconstructing 912 aggregate penalties from recorded gaps
checked the scalar formula only. The [archived vector loss](README.md)
starts with precomputed gaps. This implementation computes weighted
means, exclusions and the spatial derivative. Independent pointwise
sums and directional finite differences on 63 distinct input planes
checked that extension offline. The masks were numerical probes.
Legibility and generation quality remain unmeasured.
