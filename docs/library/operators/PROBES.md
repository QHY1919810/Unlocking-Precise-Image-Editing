# Sampling outside changed regions

Use these [NumPy functions](probes.py) to plan **measurements** on a
packed grid. They read boolean masks and return counts and local indices.
They cannot certify reuse or skip model work.

## Count touched cells

Bring old and new occupancy, newly exposed background, contact, shadows
and reflections onto the same grid. Include uncertain areas. Pass these
masks to `packed_counts` with the block height and width. A positive count
excludes the entire block. Four changed cells can occupy four different
blocks, so dividing the changed area by block area can undercount them.
Overlapping masks count a changed cell only once.

Packing starts at the upper left and uses complete rectangles. Resolve
padding and offsets explicitly before calling. For square blocks the
positive counts match the core in [refresh_mask](TEMPORAL.md).

## Plan a bounded sample

`boundary_rows` visits the nearest exterior shell first. Distance is
the maximum of the absolute row and column offsets to the closest
excluded block. A partial shell uses midpoint ranks in raster order.
The returned indices are sorted in row-major order with corresponding
distances. Empty or full exclusions yield no samples.

```python
import numpy as np
from docs.library.operators.probes import packed_counts, boundary_rows

old = np.zeros((12, 18), bool)
old[5:7, 8:10] = True
new = np.zeros_like(old)
new[6:8, 9:11] = True
counts = packed_counts([old, new], block=(2, 3))
assert counts.sum() == np.count_nonzero(old | new)
assert np.count_nonzero(counts) == 4

# Two paired observations per location plus a shared 4-byte record ID.
stride = 2 * 64 * 4 + 4
rows, distance, payload = boundary_rows(counts > 0, radius=2,
                                        row_bytes=stride, budget_bytes=3*stride)
assert len(rows) == 3 and (distance == 1).all()
assert not counts.ravel()[rows].any() and payload == 3*stride
```

Include every observation, branch and stored index in the per-location
price. The payload excludes temporary arrays, metadata, allocator overhead
and any layout conversions. The function returns NumPy indices. Verify
the range before using a narrower storage format. Grid-local indices
need an independent mapping to any combined sequence.

## Evidence and limitations

A sequence audit motivated this boundary sampling method. It had mask
and layout metadata but no saved key or value projections. The public
version exposes counts, per-row distances and a caller-supplied byte
price. [Offline tests](../../../tests/test_probes.py) cover boundaries,
partial shells, rectangular packing, repeated coverage and zero capacity.

A near-boundary sample is biased toward the edge. Do not infer a grid-wide
hit rate from it. Even outside the mask, changes to conditioning, position,
normalization or global mixing can affect the input. Check identity and
dependencies at the actual operation. Unobserved rows remain unknown.
