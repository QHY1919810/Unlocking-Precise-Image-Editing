# Projected caps and contact-edge evidence

The [NumPy operators](caps.py) describe a clipped spheroid and measure
potential edges along its projected boundary. They are independent of
a sampler and do not estimate the shape or camera parameters.

## Geometry

Use an axisymmetric ellipsoid with horizontal radius a and vertical
semiaxis b. A horizontal plane cuts it at height h below the apex.
The center lies h minus b above the plane. Elevation is the camera
angle above horizontal under orthographic projection. The image y axis
points down. Add the projected plane center to the relative outputs.

At each transverse offset, project the two extremal tangents of the
elliptical cross section. A tangent below the plane is replaced by the
corresponding rim endpoint. A shallow cap may have no visible surface
at an offset still inside the full ellipsoid. A tall cap can extend
past its contact circle. A finite near arc describes geometry alone,
even if the surface hides it. Volume is in cubic input units.

```python
import numpy as np
from docs.library.operators.caps import cap_sections, edge_offsets

columns = np.arange(41)
top, bottom, arc, volume = cap_sections(columns-20, radius=12, vertical=10,
                                        height=11, elevation=15)
# A synthetic step illustrates how to supply a measured scalar field.
expect = 24 + arc
use = np.isfinite(expect)
tone = (np.arange(48)[:, None] >= expect).astype(float)
offset, strength, found = edge_offsets(tone, columns[use], expect[use],
                                        radius=3, minimum=.5)
assert found.all() and np.max(np.abs(offset)) <= 1
```

## Readout and failure cases

Supply zero-based pixel centers. When changing scales, map an expected
row y to (y + 0.5) times scale minus 0.5, then convert offsets back by
dividing by scale. Use `strongest` for the largest candidate or `first`
for the uppermost candidate meeting both absolute and relative thresholds.
Missing observations have NaN offsets and zero strength. Report detections
over all requested columns alongside errors. A strong internal highlight
or background edge can dominate the response. Inspect context, reflections,
exposed background and temporal continuity separately.

These functions generalize projection and review calculations from a
droplet contact sequence. Rejected trials had plausible top boundaries
but visible residual arcs. The calculations do not model fluid dynamics,
occlusion ordering or optical transport. [Offline tests](../../../tests/test_caps.py)
cover limiting views, clipped tangents, missing columns and protected sites.
