# Measure surface detail and combine overlapping proposals

Use [surfaces.py](surfaces.py) on arrays from the current scene. The two measurements return scalar fields for inspection. The tile function combines feature changes that the caller has already computed. No function generates an image, selects a region or reads a historical run.

## Choose a measurement

**Folds.** Use `fold_response` when a narrow ridge or trough should remain visible within a material. Choose a scalar tone and confidence in [0, 1] for material membership. The tone may be signed. Set each radius pair in (vertical, horizontal) cells. An inner window elongated vertically can isolate a vertical fold when the outer window reaches farther across it. The result is the difference of the two confidence-weighted means, scaled by the center confidence. Both windows must meet the minimum mean confidence. Check a known smooth patch too. A material boundary can produce the same signal as a fold.

**Dark marks.** Use `dark_strokes` to measure dark details against an uneven light surface. The peak window should reach beyond a stroke onto the local background. The second window smooths that upper envelope. The nonnegative difference from the original tone measures apparent darkness in tone units. Bright specks can raise the envelope and give false positives nearby. Inspect the raw region alongside the scores. This measurement cannot check the identity of a character.

Both functions take two-dimensional finite real arrays. Supply numeric masks, with binary weights for dark marks. Zero weights exclude cells from sampling and output. Windows shrink at the image boundary. A rectangular window can reach across an excluded strip, so process separate materials separately.

## Merge proposals on a common grid

Pass `merge_changes` an iterable of (top, left, change, weights). Coordinates are integer offsets on the destination grid. Arrays have shape channels × tile height × tile width and tile height × tile width respectively. Weights in [0, 1] usually taper toward internal seams. Keep sufficient support at the outer edge.

The function divides the weighted sum by the accumulated weight before applying the destination region. It returns the correction and the total weight map. It raises an error on a requested cell below `min_weight`. A high weight cannot resolve a bias between tiles. Check their differences in overlaps before merging. Never combine changes from different trajectories or reference frames.

## Example

```python
import numpy as np
from docs.library.operators.surfaces import dark_strokes, fold_response, merge_changes

tone = np.ones((6, 9))
tone[:, 4] = .3
mask = np.ones_like(tone)
fold = fold_response(tone, mask, inner=(1, 0), outer=(1, 2), min_support=.2)
ink = dark_strokes(tone, mask, peak=(0, 1), smooth=(1, 1))
assert (fold[:, 4] < 0).all() and np.allclose(ink[:, 4], .7)

# Two estimates agree on the overlap.
change = np.full((2, 6, 6), .05)
weights = np.ones((6, 6))
tiles = [(0, 0, change, weights), (0, 3, change, weights)]
delta, coverage = merge_changes(tiles, mask, min_weight=.1)
assert np.allclose(delta, .05) and np.all(coverage[:, 3:6] == 2)
```

## Historical scope

The [archive catalog](../index.json) lists these revisions in the early-scenes collection as source-only. They predate the current protocol.

| Case and revision | Historical source | Adaptation |
| --- | --- | --- |
| fabric Y094 | Local confidence-weighted means in `pool89`, lines 813–820 | Caller-defined windows and confidence, with a support test at both scales |
| herbal-shop AD063 | Upper envelope in `drawer_shade`, lines 694–698 | Read-only density measurement with binary exclusion. The old pixel adjustment is omitted |
| rendering AC072 | Weighted accumulation in `meter`, lines 498–509 | Caller-supplied feature changes, explicit coverage checks and protected destinations |

The [tests](../../../tests/test_surfaces.py) use small deterministic arrays. They establish numerical properties only. No historical score or model quality claim follows from them.

