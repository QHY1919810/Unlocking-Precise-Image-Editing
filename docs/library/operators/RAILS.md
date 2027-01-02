# Thin structures and local magnification

Use [these operators](rails.py) on feature maps from the current scene. NumPy
1.20 or later provides the sliding windows. No model or file access is required.

## Follow a thin structure

For a bent support, supply a chain of pixel centers to `path_weights`. The
maximum over round-ended segments avoids summing opacity at joints. A one-cell
expansion can keep a narrow branch visible on a coarse grid. Inspect gaps
before enabling it. Separate objects one or two cells apart can merge. Locked
cells stay empty. Check attachment to the parent object independently.

For a straight feature, `axial_average` follows the tangent so that adjacent
samples share a signed distance from the axis. A scale below one samples
closer to the center. Each offset gets a vote if any bilinear support remains.
Long offsets give extra weight to endpoints and can jump over occlusions.
Split the interval at discontinuities. Exclude unwanted source donors with
`excluded`. Use `fixed` to suppress both source use and destination updates.

```python
import numpy as np
from docs.library.operators.rails import path_weights, axial_average, knot_grid
from docs.library.operators.flight import sample_visible

y, x = np.indices((12, 16))
features = np.stack([x + y, x - y]).astype(float)
branch = path_weights(x.shape, [(2, 7), (6, 5), (11, 6)],
                      radius=0.6, feather=0.8, expand=True)
result, count = axial_average(features, [(3, 4), (12, 7)], [-2, 0, 2],
                              radius=1, feather=0.7, fixed=x < 2)
assert np.array_equal(result[:, count == 0], features[:, count == 0])

# Give the middle four columns eight columns in the working grid.
edges = [(0, 0), (4, 6), (12, 10), (16, 16)]
rows = [(0, 0), (12, 12)]
xy, clipped = knot_grid(x.shape, edges, rows)
zoom, supported = sample_visible(features, xy)
back, back_clipped = knot_grid(x.shape, edges, rows, inverse=True)
restored, back_supported = sample_visible(zoom, back)
assert supported.all() and back_supported.all()
```

## Inspect scale changes

`knot_grid` pairs destination and source **edges** on both axes. Returned
coordinates use pixel centers starting at zero. Check the clamping mask even
when all samples have support. A fractional edge sample can be replicated.
Swapping the knots reverses the continuous map. Two passes of interpolation
can permanently blur compressed detail. Check preservation on the original
grid. A separately computed fixed mask is needed in each coordinate system.

## Origin and limits

* SceneLift helicopter AN116 used several samples along a sloped shaft. This
  adaptation uses a unit tangent, a perpendicular offset, bilinear sampling
  with exclusion and a round cap. The original used horizontal offsets,
  vertical residuals, cubic sampling and an extra material reference.
* The polyline comes from a branch attachment repair. The optional maximum
  uses zero padding to prevent support from wrapping to the opposite edge.
* C³-Edit c3_0060 B007 and B008 share the same piecewise coordinate map.
  The different noise and conditioning schedules remain outside this API.

[Offline tests](../../../tests/test_rails.py) cover endpoint bias, oblique
profiles, edge clipping, donor rejection and locked sites. They make no
claim about generation quality or automatic detection of object boundaries.
