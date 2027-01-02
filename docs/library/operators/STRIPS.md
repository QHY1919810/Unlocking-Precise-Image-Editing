# Exposed tone and detail in curved bands

Use the [NumPy operators](strips.py) when a moving boundary exposes
a surface with similar material on both sides. Check the new area
and the reflection independently. A plausible mean can conceal a
featureless stripe.

## Estimate the low frequencies

Select two strips of known material from the current scene. Supply the
target and fixed masks separately. `side_prior` uses all eligible samples
on each side of a row. It excludes targets and fixed sites from both
means. Unlike [bridge_columns](WINDOWS.md), it can use donors away
from a contaminated edge. The caller must exclude other surfaces.

The interpolation anchors are the means of the column indices. The
optional smoothing pass applies weights of one quarter, one half and
one quarter to both anchor coordinates and tones across three supported
rows. It leaves endpoints and neighbors of unsupported rows alone.
The target must lie strictly between the inner edges of the strips and
between the resulting anchors. Missing support preserves the input.
This prior cannot reconstruct ripples or identify a material boundary.

## Check detail after alignment

`band_stats` takes a signed depth for every site. For example, subtract
a predicted boundary row from the observed row in a common coordinate
system. This is vertical displacement, not normal distance. Exclude
columns without a valid reference and provide finite placeholders there.
Use the same valid support for both observations. Compare counts, means
and population standard deviations. Empty bands have undefined moments.

```python
import numpy as np
from docs.library.operators.strips import side_prior, band_stats

y, x = np.indices((18, 30))
tone = .1*x + .2*y
hole = (x >= 10) & (x < 20)
prior, ok = side_prior(np.where(hole, 0, tone)[None], x < 7, x >= 23,
                       hole, minimum=3, smooth=True)
np.testing.assert_allclose(prior[0], tone)
depth = y - (5 + .02*(x-15)**2)
count, mean, std = band_stats(tone, depth, [(0, 3), (3, 6)], excluded=~ok)
assert np.all(count > 0) and np.all(std > 0)
```

A droplet sequence used smoothed side samples and measured bands
relative to a projected rim. A rejected edit had low error off to
the sides but lost contrast in a strip below the contact. The public
prior uses measured anchor positions and an optional single smoothing
pass. It omits scene geometry and blending schedules. A change in
contrast alone cannot establish optical accuracy or temporal continuity.

[Offline tests](../../../tests/test_strips.py) cover irregular donors,
missing support, exclusion, smoothing, extrapolation and interval limits.
