# Inspect a warp before sampling

[geometry.py](geometry.py) provides four NumPy functions for local grid
orientation, occlusion and contour checks. Use H × W × 2 inverse grids.
Each destination node stores an (x, y) source location in pixel-center
units. Keep each continuous surface in its own grid. A jump between depth
layers can look like a fold if the two grids are joined at the boundary.

## Detect a fold and reduce a proposed move

`cell_bounds(xy)` returns two (H−1) × (W−1) arrays. They hold the smallest
and largest Jacobian determinant in each bilinear cell. The determinant
is affine in the two local coordinates, so testing all four corners gives
the exact extrema in real arithmetic. A negative minimum flags reversed
orientation somewhere in the cell. A zero minimum indicates a singularity.
A positive average can hide a bad corner. A deliberate mirror reverses
orientation too.

`limit_grid_step(current, proposed, floor=..., fixed=...)` moves toward
the proposed grid with one fraction for the whole field. The optional
boolean destination mask pins nodes at their current coordinates. The
starting grid must meet a positive area floor. Identity has determinant 1.
The function tries 1, 1/2 and successive halves through 2⁻³². It returns
the first admissible grid and fraction, or a copy of the start and 0.

For each trial it checks the entire straight interpolation from the start.
At every cell corner the determinant is quadratic in time. The check
includes an interior minimum if one exists. For example, interpolating
between identity and a half turn collapses the grid midway even though
both endpoints preserve area. Use a margin above zero for floating-point
roundoff. Budget several temporary grid-sized arrays during the search.

This limits local inversion and compression. A single cell can reduce the
whole move. Recheck the requested motion, global overlap, stretch and
out-of-bounds samples separately. A positive determinant alone cannot
detect a long thin cell or two distant regions mapping to the same place.

## Inspect visible sampling support

`visible_taps(xy, fixed=..., occluded=..., front=...)` uses the boolean
masks and boundary rules of [sample_visible](FLIGHT.md). It returns
surviving bilinear weight before renormalization, the weighted source
centroid after renormalization and a usable mask. The weight is zero at
fixed, off-grid and rear-facing destinations. With weight at most 1e-10
the cell is unusable and the centroid falls back to the destination.
Inspect the usable mask before comparing the centroid with the request.
A tiny positive weight may still yield a usable but biased sample.

## Inspect one exposed arc

`radial_clearance(points, center, angles, radii)` accepts (..., 2) xy
points and one center. Use at least two strictly increasing angles in
degrees spanning less than 360 degrees. Supply a positive radius at each
angle. The profile interpolates linearly, including across the seam.
Angles increase from +x toward +y. The center uses angle zero.

The result is observed radius minus expected radius in the input units.
Negative values are inside. This is a radial measurement for star-shaped
contours. It cannot choose the correct edge in a reflection or resolve
multiple intersections. Select visible samples first and compare the
same angles across observations. Inspect local gaps even when a global
fit looks good.

```python
import numpy as np
from docs.library.operators.geometry import (
    cell_bounds, limit_grid_step, radial_clearance, visible_taps,
)

y, x = np.indices((4, 6), dtype=float)
start = np.stack((x, y), axis=-1)
fixed = x >= 3
proposal = start + [4, 0]
grid, fraction = limit_grid_step(start, proposal, fixed=fixed, floor=.5)
low, high = cell_bounds(grid)
mass, center, usable = visible_taps(grid, fixed=fixed, occluded=fixed)
assert fraction == .125 and low.min() >= .5
assert mass[0, 2] == .5 and usable[0, 2] and center[0, 2, 0] == 2
assert radial_clearance([3, 0], [0, 0], [0, 180], [4, 4]) == -1
```

The grid checks are new safeguards for the [helicopter and cockpit maps](FLIGHT.md)
and [layer reprojection](CORRESPONDENCE.md). The historical programs did
not run this limiter. The contour check generalizes a radial profile from
a sequence review. [Offline tests](../../../tests/test_geometry.py)
exercise geometry, occlusion, invalid inputs and failure cases. They do
not measure model quality.

