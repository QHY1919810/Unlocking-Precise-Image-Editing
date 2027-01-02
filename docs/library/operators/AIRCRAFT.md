# Aircraft lighting and alignment

[Implementation](aircraft.py) · [Offline tests](../../../tests/test_aircraft.py) · [Viewpoint geometry](FLIGHT.md) · [Visibility masks](WINDOWS.md)

Use these operations independently on finite, current-scene feature maps in C × H × W order. They do not run a model. Recalibrate masks and gains for each input.

## Estimate a lighting change from visible patches

Choose comparable patches in light and shade, plus one distant sample of the atmospheric veil. Use boolean reference masks. Let T be the lit mean minus the shaded mean and V the distant mean minus the midpoint of the first two means. The returned change is the region weight times (contrast × facing × T − clearing × V). Facing is a signed map in [−1, 1]. Protection excludes sites from both estimation and application. Empty references raise an error. Different materials or clipped highlights can confound the estimate. Inspect T and V before applying a change.

```python
import numpy as np
from docs.library.operators.aircraft import airlight_delta, line_residual

y, x = np.indices((12, 16))
a = np.stack([x, y, x+y]).astype(float)
guard = y >= 10
region = ((x > 2) & (x < 13)).astype(float)
delta, tone, veil = airlight_delta(
    a, (x > 12) & (y > 3), (x < 3) & (y > 3), y < 2,
    x/7.5-1, region, contrast=.1, clearing=.05, protected=guard)
assert np.all(delta[:, guard] == 0)
detail = line_residual(a, region*(~guard), direction="horizontal", ridge=.4)
assert np.all(detail[:, guard] == 0)
```

## Align an existing shifted prediction

Use **align_shifted** when an auxiliary prediction came from inputs shifted together by integer dx, dy. Positive offsets move the inputs right and down. At destination (x, y), blend the base prediction with the auxiliary sample at (x + dx, y + dy). A fixed destination or a missing sample retains the base. Support records geometric availability independent of the blend weight. Values must be in [0, 1]. This operation does not request an auxiliary pass. It assumes the offset is known and does not undo model changes near padded edges.

## Separate line detail

**line_residual** solves (L + ridge I) u = L a along each horizontal or vertical line. L is the path graph Laplacian with each edge weighted by the smaller endpoint weight. The tridiagonal solve costs linear time in the number of feature values. It removes a constant component on every connected run. A larger ridge attenuates the response. Choose a positive ridge of at least 1e-12 and avoid very small values on long runs. Zero weight disconnects a site. Use [strip_smoothing](local_edges.py) for a moving average.

## Place marks on a tilted ring

**project_ring** takes angles in degrees clockwise from the right and nonnegative radii relative to two axis scales. For u = r cos θ and v = r sin θ, divide both by 1 − depth × v before scaling and translating. A zero depth gives a flat ellipse. Points at or beyond the horizon raise an error. The function returns coordinates only. Check clearance from foreground boundaries before using them.

## Origins and limits

* SceneLift helicopter AN103, lines 636–657, supplies the three-reference lighting model.
* Cockpit AM038, lines 316–321 and 343–353, aligns a shifted prediction and restores missing borders. This adaptation limits blend weights to the unit interval.
* Hangar AK079, lines 251–261, uses a horizontal second difference and iterative solve. This adaptation replaces cyclic neighbors and fixed sweeps with an open, weighted chain and a direct solve. Its outputs can differ near boundaries and masks.
* The ring projection generalizes a perspective layout for circular markings.

Tests check numerical identities, rejection cases and protected areas. They do not establish a gain in generated image quality.

