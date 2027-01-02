# Moving connected parts

A mechanical arm can rotate and change its projected length while the shaft keeps its width. Moving each piece independently risks gaps at the joints. [linkage.py](linkage.py) uses a single list of corresponding anchors for links and circular joints. Each part reads the original features, so a new part can cross an old one without copying an earlier update.

## Try two links with a common pivot

Run from the repository root with NumPy. The example supplies both poses. It clears the previous footprint, paints the new links, and restores the visible pivot last.

```python
import numpy as np
from docs.library.operators.linkage import move_linkage

features = np.zeros((1, 13, 16))
features[0, 2, 2:9] = 1.
features[0, 2:9, 8] = 1.
features[0, 2, 8] = 3.
before = [(2, 2), (8, 2), (8, 8)]
after = [(8, 2), (8, 8), (12, 8)]
out, pending = move_linkage(
    features, before, after,
    links=[(0, 1, .4), (1, 2, .4)],
    joints=[(1, .4)], vacant=features[0] > 0, steps=3,
)
assert not pending.any()
assert out[0, 8, 8] == 3.
assert out[0, 2, 2] == 0.
```

## Coordinate and layer conventions

Features use (channels, height, width). Coordinates are (x, y) in feature cells with the top left center at (0, 0). The masks are boolean arrays of shape (height, width). Supply projected source and destination points in matching order. The operator does not infer a pose, perspective or physical constraints.

* **One shaft.** `link_grid(shape, source, target, radius=..., feather=...)` returns inverse coordinates and a soft round-ended footprint. Each endpoint pair describes the same ordered part. A destination point's projected fraction along the centerline maps to the same fraction on the original link. Its signed transverse distance stays unchanged. Past an endpoint, the extra distance stays unscaled to preserve the cap. A zero-length link has no orientation. Use a joint for an isolated point.
* **Vacated cells.** `fill_vacancies(features, vacant, steps=..., protected=...)` averages available four-neighbor samples, advancing one layer per iteration. Protected cells are excluded from both reading and writing. Exterior cells never wrap. Each unresolved site retains its input and is flagged. Repeated averaging can erase texture, so test it on a nearby visible strip first. A checkerboard can be reconstructed with the wrong contrast even when every hole has support.
* **Connected assembly.** `move_linkage` first clears the supplied old footprint. Pass `vacant=None` to leave it intact. Each link contains two zero-based anchor indices and a radius. Each joint contains one anchor index and a radius. Links are painted in list order, then joints in list order. Circular joints translate without rotation. Feather width is in grid cells and is shared across parts. At crossings the last opaque layer wins. Split the operation or supply a different visibility model if the depth order changes along one link.

## Review the result

A protected foreground object cannot serve as a donor. A missing projection or any contributing protected bilinear sample skips the update at that destination. The returned `pending` mask includes unsatisfied updates and vacancies, except where later opaque paint replaces them. A partially transparent update cannot clear an unresolved background. Protected destinations stay unchanged. Inspect both the mask and the feature values, especially the old position, thin edges, junctions and any exposed background.

The geometry and layer order derive from the orrery development case [AP102, link transport and part placement](../../../inference/scenes/orrery/AP102/program.py#L87-L133). The [original context propagation](../../../inference/scenes/orrery/AP102/program.py#L46-L60) also used hand-calibrated masks and scene-specific repair steps. This adaptation uses hard vacancy masks, bounded propagation, bilinear sampling and explicit unresolved sites. Projection schedules, stored features and case parameters are outside its scope.

Run `python -m unittest discover -s tests -p test_linkage.py -v` for endpoint, overlap, vacancy, protection and failure checks. They measure numerical behavior only.
