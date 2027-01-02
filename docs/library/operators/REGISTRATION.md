# Register a panel before measuring an edit

Use [registration.py](registration.py) on aligned feature maps or scalar observations from the current task. The functions return coordinates, indices and bounds. Inspect the proposed correspondence before applying it to another panel.

## Perspective on a flat surface

Give `quad_grid` four source coordinates in (x, y) order. They correspond to the destination's top left, top right, bottom right and bottom left sample centers. The output shape uses (height, width). The grid includes the corners and uses zero-based pixel centers. Convert coordinates measured at pixel edges to this convention first.

The function fits a projective transform after centering and scaling the source coordinates. Crossed, concave and nearly degenerate quads raise an error. Both winding directions are allowed. A valid quad can still be mirrored or start at the wrong corner. Check a known asymmetric landmark and make sure the surface is planar.

```python
import numpy as np
from docs.library.operators.registration import quad_grid, fit_band_swaps, mark_window
from docs.library.operators.flight import sample_visible

panel = np.arange(48, dtype=float).reshape(1, 6, 8)
grid = quad_grid([[1, 0], [6, 0], [7, 5], [0, 5]], (6, 8))
fixed = np.zeros((6, 8), dtype=bool)
fixed[0, 0] = True
view, valid = sample_visible(panel, grid, fixed=fixed)
assert valid.sum() == 47 and view[0, 0, 0] == panel[0, 0, 0]

observed = np.roll(panel, 3, axis=1)
rows, cols, best, second = fit_band_swaps(panel, observed, (2, 4))
assert best == 0 and second > best
np.testing.assert_array_equal(panel[:, rows, :][:, :, cols], observed)

tone = np.ones((6, 8))
tone[2:4, 5:7] = .1
window = mark_window(tone, threshold=.4)
assert window == (slice(2, 4), slice(5, 7))
```

[Visible sampling](flight.py) expects the same spatial shape for source and destination. Locations outside the source grid are handled by that sampler. Use its support mask to check coverage separately from the fitted coordinates.

## Exchanged bands

`fit_band_swaps` takes matching channels × height × width arrays and the number of equal bands along each axis. For each axis the candidates are the identity and every single pair exchange. The search minimizes mean squared error jointly over the two axes. Each axis with n bands contributes 1 + n(n−1)/2 choices. The product of the two counts determines the number of full panel comparisons. Use small grids.

The returned indices map reference values into observed order. Reuse them only on panels sharing the same arrangement. Compare the best error to the measurement noise and to the runner-up. Repeating patterns can tie. A three-cycle can leave a large residual even when the winner is unique. In either case, withhold the transfer until the correspondence is established.

## Isolated marks

`mark_window` takes a two-dimensional tone patch in [0, 1]. It estimates the background by its median. A cell qualifies when the absolute deviation exceeds the threshold times the greater distance from the median to either endpoint. The result is a pair of half-open row and column slices with optional (vertical, horizontal) padding clipped to the patch. An empty detection returns `None`. The caller must check for this before indexing.

Start with a tight search region dominated by background. One stray high-contrast dot can expand the box. A dense foreground can reverse the background estimate. Check the observed bounds before selecting feature support.

## Source and evidence

The [archive catalog](../index.json) locates the source programs.

| Collection | Case and revision | Extracted operation |
| --- | --- | --- |
| rise12 | hybrid_reasoning_8 B002, lines 88–102 | Four-point perspective mapping with explicit corner and stability checks |
| rise12 | logical_reasoning_95 B001, lines 91–110 | Joint discrete registration with a second-best error for ambiguity checks |
| veriedit-ve8 | chart_0015 B002, lines 146–154 | Median-contrast bounding window separated from the multiscale update |

These adaptations omit historical answers, task geometry and inference schedules. The [offline tests](../../../tests/test_registration.py) check correspondence, protection, ambiguity and invalid inputs. They do not measure model performance.

