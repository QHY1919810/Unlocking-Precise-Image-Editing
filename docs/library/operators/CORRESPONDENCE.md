# Correspondence across reflections, curved strips and overlapping layers

Use [correspondence.py](correspondence.py) with channels × height × width feature arrays from the current scene. Check orientation, alignment and occlusion before using any score. The functions use NumPy on small crops and have no model or file dependencies.

## Compare a reflection

`cosine_loss` measures disagreement in a rectangular set of low-frequency coefficients of the orthonormal type-II discrete cosine transform (DCT). Pass the number of modes and the desired reference flips in (vertical, horizontal) order. A reflection reverses the sign of odd modes on its axis.

Each crop's coefficients are divided by the square root of its area. A constant therefore has the same first coefficient across crop sizes. The loss sums squared differences across retained modes and averages over channels. It returns this loss and the derivative with respect to the observed crop. Keeping all modes at equal sizes gives ordinary mean squared error after the requested flips.

Use crops representing the same extent and perspective. Truncating the spectrum ignores fine errors. A score near zero can hide missing strokes or altered texture. Check fine detail separately and crop out unrelated surroundings before measuring.

## Follow a curved strip

`strip_spectrum` takes a horizontal center in each row and evaluates that row's cosine series at equally spaced positions around the center. Positions are zero-based cell centers. Spacing can vary by row. The strip must stay within the input. The function returns channels × height × modes. The first mode is the sampled mean. Higher modes describe variation across the strip.

Use matching sample counts and align corresponding rows before comparing strips. The interpolation uses the entire input row, so a distant value can influence a fractional sample. Crop to a trusted area first. The implementation builds a width-by-width cosine matrix. Avoid very wide inputs.

## Reproject layers

`reproject_layers` reads a sequence of (source grid, opacity) pairs from back to front. Each height × width × 2 grid gives inverse coordinates in (x, y) order. Every layer reads the original input. Opacity controls how much of the current composite to replace. The second return value measures total effective coverage, including contributions of earlier layers.

Use a boolean `fixed` mask to lock destination cells and `occluded` to exclude source taps. The [visible sampler](flight.py) renormalizes remaining bilinear weights. An unsupported sample leaves the composite unchanged. By default, off-grid samples are skipped. Choose `outside="reflect"` only when a mirrored continuation across the outer cell edges is appropriate. Reflection can duplicate a boundary feature. Check overlaps in both the composite and coverage map.

## Example

```python
import numpy as np
from docs.library.operators.correspondence import cosine_loss, strip_spectrum, reproject_layers

y, x = np.indices((6, 8))
a = (x+2*y)[None].astype(float)
cost, grad = cosine_loss(a, a[:, ::-1], modes=(4, 5), flip=(True, False))
assert cost < 1e-24 and np.allclose(grad, 0)

centers = np.linspace(2, 5, 6)
strip = strip_spectrum(a, centers, samples=5, modes=3)
assert strip.shape == (1, 6, 3)

grid = np.stack([x-1, y], axis=-1)
opacity = (y > 1).astype(float)
fixed = x == 4
out, coverage = reproject_layers(a, [(grid, opacity)], fixed=fixed)
assert np.array_equal(out[:, fixed], a[:, fixed])
assert not coverage[:, 0].any()
```

## Provenance

The [archive catalog](../index.json) identifies both source programs in the c3-edit-pilot collection.

| Revision | Historical operation | Adaptation |
| --- | --- | --- |
| c3_0013 B072, lines 162–178, 214–216 and 279–300 | Cosine parity and comparisons across sizes | Area normalization and an analytic observation derivative |
| c3_0013 B072, lines 188–204 and 219–220 | Continuously shifted bases along a moving contour | Caller-defined centers, spacing and mode count |
| c3_0024 B016, lines 208–221 and 240–243 | Ordered inverse sampling from a shared feature estimate | Arbitrary layers, coverage reporting and masks for both sides |

[Offline tests](../../../tests/test_correspondence.py) check numerical behavior, ambiguity from omitted modes, boundary handling and protection. No historical coordinates, targets, schedules or benchmark results are required. Model quality needs a separate evaluation.

