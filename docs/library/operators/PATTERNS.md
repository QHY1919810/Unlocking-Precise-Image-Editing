# Fine patterns and stationary markings

[NumPy operators](patterns.py) for checking phase, tracking isolated points
and selecting a contrast component of a feature residual.

## Compare patterns under a known transform

`frequency_moments` computes a weighted mean of the background-subtracted
signal times a positive complex exponential at arbitrary frequency pairs.
Supply radians per grid cell. Keep the complex values to test alignment.
Magnitude alone loses phase, so a shifted pattern can have a good magnitude
match. At zero frequency the result is the weighted mean above background.

If corresponding positions obey `q - target_origin = A @ (p - source_origin)`,
evaluate the source at `frequencies @ A` and the target at `frequencies`.
This follows by substitution in the phase. Match the spatial support and
sample weights. Resampling, clipping and aliasing can break equality.

```python
import numpy as np
from docs.library.operators.patterns import frequency_moments, point_contrast, ink_projection

y, x = np.indices((15, 21))
tone = ((x % 5 == 1) & (y % 4 == 2)).astype(float)
features = np.stack([tone, .2*tone + .3])
freq = np.array([[.3, .4], [-.7, .2], [1., 0.]])
args = dict(origin=(10, 7), background=[0, .3])
left = frequency_moments(features, freq*[-1, 1], **args)
right = frequency_moments(features[:, :, ::-1], freq, **args)
np.testing.assert_allclose(left, right, atol=1e-12)

margin, valid = point_contrast(tone)
peaks = valid & (margin > .5)
delta, direction = ink_projection(features, features, tone, 1-tone,
                                  valid.astype(float), ridge=.01, limit=.5)
assert peaks.any() and not delta[:, ~valid].any()
```

## Separate isolated points from lines

`point_contrast` reports the smallest signed advantage of a strict extremum
over its four direct neighbors. A bright point has positive margin. A dark
one has negative margin. A ridge tied with a neighbor has zero margin.
Compare the **intersection** of thresholded peaks on the common valid
support after registration. Report each count separately. A count match
does not establish that the dots stayed at the same sites. The diagnostic
does not measure diagonal connectivity or identify an object.

## Select a marking correction

Use disjoint weights for marks and their surrounding material. Pick the
target region independently. Set excluded sites to zero in all three
weights. `ink_projection` subtracts the region mean of the residual,
projects along the regularized contrast direction and caps the scalar
coefficient before multiplying by the region weight. Ridge is in units of
squared feature contrast. Very similar samples suppress the update.
Clipping can change the mean of the correction. Inspect it before use.

## Sources and limits

* PaintBench paint_0411 B001 and paint_0478 B001 used reflected and
  sheared frequencies. The public transform normalizes by weight mass.
* SceneLift hangar AK087 used a contrast direction from two reference
  regions and a bounded local residual. Scheduling stays outside the API.
* A rejected dial restoration motivated the four-neighbor diagnostic.
  The public implementation excludes incomplete crosses at boundaries.

[Offline tests](../../../tests/test_patterns.py) cover phase, symmetry,
weakest-neighbor contrast, ties, exclusions and weak reference contrast.
These are numerical checks. They do not establish generation quality.
