# Local refresh between video frames

[NumPy reference implementation](temporal.py) for the final step of an
image-to-video sequence. The two inputs to the scheduling decision are
the history of the source frame and the support of the motion. The code
does no generation, storage or cache lookup. Use NumPy 1.20 or later.

## Decide which state can be carried forward

Start from a fresh encoding on the first edit. Only supply
`verified_parent` for the immediately preceding accepted frame. Before
doing so, verify the input identity, frame order, selected attempt,
configuration, parent conditioning, terminal step, array integrity and
shape. Decode that state and compare it to the accepted input with the
same conversion. On a gap, rejected attempt, mismatch or unavailable
state, re-encode the actual input and supply only `fresh`. A diagnostic
probe is insufficient. Do not reuse attention values for a new condition
on the strength of this check.

## Compute the prediction

Form the union of motion, new occlusion, revealed background, contact,
changing shadows and reflected motion. Include secondary motion such as a
following gaze. Expand the union into a halo on the base grid. Protection
can trim the halo, but every cell touched by the union stays active.
The halo cannot account for global attention or an unknown receptive field.

```python
import numpy as np
from docs.library.operators.temporal import refresh_mask, terminal_prediction

# Synthetic feature maps for one step with an already verified parent.
motion = np.zeros((12, 16), bool)
motion[4:7, 5:10] = True
active, core = refresh_mask(motion, block=2, halo=1)
base = np.ones((2, 6, 8))
ref = np.zeros((2, 3, 4))
current, velocity = ref + 0.2, ref + 0.1
pred, used = terminal_prediction(current, ref, velocity, active,
                                 sigma=0.5, verified_parent=base)
assert used[core].all()
assert np.array_equal(pred[:, ~used], base[:, ~used])
cold, full = terminal_prediction(current, ref, velocity, active,
                                 sigma=0.5, fresh=base)
assert full.all()
```

On active cells, add the bilinearly resized residual
`current - reference - sigma * velocity` to the base. Outside those cells,
copy the base feature values. The fresh branch uses every cell. The
working grid may be smaller than the base. Use matching channels and
coordinate conventions. The reference implementation combines linear
terms before resizing in double precision. Intermediate rounding in a
low-precision sampler can change the result.

## What the evidence covers

The approach comes from successive-frame experiments with a falling
transparent sphere and a droplet with a moving reflection. The former
used verified parent terminals and a finer output grid. The initial
droplet edits exercised the fresh path. The public functions isolate
the scheduling and arithmetic. They do not replay a model or decide
acceptance. A frozen cell count cannot predict elapsed time. Decoding
can change pixels beyond the active region. Inspect both frame-to-frame
and first-frame drift, including occlusion boundaries and static detail.

[Offline tests](../../../tests/test_temporal.py) cover single-cell motion,
occlusion and reveal, halo boundaries, full refresh, half-pixel sampling,
repeated updates and invalid inputs.
