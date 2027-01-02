# Panel boundaries, repeated stripes and tile seams

Use [these NumPy functions](boundaries.py) to prepare local coordinates
and diagnose disagreements before merging feature changes. Supply the
geometry for the current input. There are no stored scene coordinates.

## Rotate a display inside a fixed aperture

`panel_grid(shape, center, half_size, angle=..., drop=..., inset=..., feather=...)`
returns an H × W × 2 inverse grid, stationary coverage and a boolean
clamping flag. Shape is (height, width). The other pairs use (x, y)
order in pixel-center units. Half sizes give distances from the center
to the horizontal and vertical limits. Inset distances keep reads inside
the display. The inset rectangle must fit the source.

A positive angle rotates the **sample coordinates** clockwise in degrees
on a y-down grid. The apparent motion of the content is opposite. A
positive drop subtracts from the rotated source y. Coverage is a product
of two linear ramps of the given positive width. Only covered sites can
raise the clamping flag. Inspect those sites for stretched edge values.
Use the grid with [visible sampling](FLIGHT.md) and apply coverage to
the update. Protect marks inside the panel separately with
[overlay handling](OVERLAY.md).

## Compare two families of narrow stripes

`stripe_weights(coordinate, region, first, second, width=...)` takes a
scalar H × W field, region weights in [0, 1] and two vectors of centers.
Use a projected position for straight stripes or a distance field for
curves. Each family sums Gaussian responses exp(−(distance/width)²),
multiplies by the region and normalizes to unit mass. A family with
mass below 1e-12 is rejected. A partial stripe contributes less mass
than a complete one.

The first two outputs are spatial weights for measuring material means.
The third is their total variation distance. Zero means identical spatial
support and weights. One means disjoint support. Check feature contrast
as well. Separate samples can still describe indistinguishable materials.

## Prepare tiles and inspect disagreement

`tile_taper(shape, bounds, margin=..., width=...)` uses the full canvas
shape and half-open (top, bottom, left, right) bounds. Weights decrease
toward internal tile edges. At each such edge the ramp is
clip((distance from the outermost cell − margin)/width, 0, 1).
Multiply the ramps at corners. External canvas edges stay untapered.
Check total coverage. A narrow tile or insufficient overlap can leave
a gap.

`overlap_error(tiles, shape)` accepts the same (top, left, change, weights)
records as [merge_changes](SURFACES.md). Changes are C × H × W and local
weights are H × W in [0, 1]. For each unordered pair at a cell, average
the squared difference across channels and weight it by the product of
the two tile weights. The two outputs are the square root of the weighted
mean and the sum of pair weights. The implementation accumulates a running
mean and variance in one pass. It does not store all pairs.

**Inspect the pair weights first.** A zero weight means no comparison.
Two identical but biased proposals also yield zero error. Compare the
final result with the source in protected areas and inspect boundaries
after decoding. Misregistration or different tile context can cause a
large discrepancy even when individual proposals look plausible.

```python
import numpy as np
from docs.library.operators.boundaries import overlap_error, tile_taper

shape = (6, 10)
tiles = []
for left, right, value in [(0, 7, 0.), (3, 10, .25)]:
    w = tile_taper(shape, (0, 6, left, right), margin=0, width=3)
    tiles.append((0, left, np.full((2, *w.shape), value), w))
error, pairs = overlap_error(tiles, shape)
assert np.count_nonzero(pairs) == 12
assert np.allclose(error[pairs > 0], .25)
```

The panel adapts [cockpit AM103](../../../inference/scenes/cockpit/AM103/program.py#L140-L160).
Stripe sampling adapts [hangar AK101](../../../inference/scenes/hangar/AK101/program.py#L177-L180)
and its [material estimate](../../../inference/scenes/hangar/AK101/program.py#L298-L306).
The taper generalizes an overlapping fit from a lighting task. The
pairwise diagnostic is a new check. [Offline tests](../../../tests/test_boundaries.py)
verify geometry, masking, support and numerical behavior. No model
quality claim follows from these tests.

