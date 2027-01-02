# Compare partially overlapping row observations

Two boundary probes can select different rows, even with the same byte
budget. Compare the same grid positions before counting identical inputs.
[compare_rows](rowcheck.py) is an offline NumPy diagnostic. It neither
loads a cache nor runs a model.

## Pair the measurements

First verify the parent chain, sampling point and mapping from local
indices into the model layout. Supply independently recorded site labels
for both sides. Use the same lineage label only for a verified pair.
Identify the operation, stage, branch, step and block precisely. Record
the weights, conditioning, layout, schedule and backend, including any
precision or kernel settings that affect the measurement. The function
checks labels for equality. It cannot verify their provenance.

Pass unique integer positions in [0, grid_size) and a matrix with one
row per position and one column per channel. Use native NumPy uint16
words holding raw bfloat16 bits. A numeric cast to integers loses the
bit pattern. Empty samples need an integer index array and a matrix
with zero rows and the correct positive channel count.

```python
import numpy as np
from docs.library.operators.rowcheck import compare_rows

# A synthetic pair with the same context and a different sampling order.
site = dict(lineage="sample", operation="linear", stage="input",
            step=1, block=0, branch="a", weights="v1", conditioning="c",
            layout="raster", schedule="fixed", backend="example")
before = np.array([[0x3f80], [0x0000], [0x4000]], dtype=np.uint16)
after = np.array([[0x8000], [0x3f80], [0x4000]], dtype=np.uint16)
groups = compare_rows([5, 1, 4], before, [1, 5, 3], after, grid_size=6,
                      reference_site=site, current_site=dict(site))
assert groups["exact"].tolist() == [5]
assert groups["different"].tolist() == [1]
assert groups["reference_only"].tolist() == [4]
assert groups["current_only"].tolist() == [3]
```

## Interpret the groups

Only shared positions enter the comparison. A NaN or infinity on either
side puts the entire row in `nonfinite`. Among the remaining rows, every
word must match for `exact`. Opposite signs of zero count as `different`.
Positions observed on one side are reported separately. Those absent
from both sides have no result. Report all counts and the size of the
sampled intersection. An empty intersection provides no comparison.

For missing evidence, a mismatched context or an uncertain dependency,
keep full computation. An identical input does not establish identical
outputs, determinism, safe reuse, image quality or speed. Context labels
alone cannot detect a wrong row mapping. Check the surrounding image
and the intended change separately.

## Evidence

Earlier sequence logs motivated the alignment check. Replaying index
lists reproduced three intersection sizes without accessing model data.
The public version requires matching context labels, including conditioning,
and separates missing and nonfinite observations. Offline checks used
66 distinct images to derive test rows with controlled perturbations and
an independent per-position comparison. A separate exhaustive one-word
check classified all 65,536 bfloat16 patterns. [Regression tests](../../../tests/test_rowcheck.py)
cover signed zeros, nonfinite values, missing samples, reordering and
invalid inputs.
