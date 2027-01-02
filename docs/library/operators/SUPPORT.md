# Spatial support

Use [support.py](support.py) to separate clear regions from uncertain boundaries, find feature directions that retain energy after local averaging, and locate isolated errors. These NumPy functions take arrays from the current scene. They have no model or file dependencies.

## Check a panel and its surroundings

```python
import numpy as np
from docs.library.operators.support import rounded_regions, smooth_modes, region_peaks

y, x = np.indices((24, 32))
labels = rounded_regions(x.shape, (3, 3, 24, 17), (4, 1, 4, 1),
                         margin=.6, shadow=(3, 3), protected=(x == 9))
features = np.stack([x, y, (x + y) % 2]).astype(float)
rows, scores, center = smooth_modes(features, (labels == 1).astype(float),
                                   count=2, radius=1, ridge=.01)
maps = np.einsum("kc,chw->khw", rows, features-center[:, None, None])
observed = features.copy()
observed[:, 21, 28] += 2
means, peaks, xy, counts = region_peaks(features, observed, [labels == 0, labels == 2])
assert tuple(xy[0]) == (28, 21) and means[0] < peaks[0] == 2
assert means[1] == peaks[1] == 0
```

* **Choose regions.** Use pixel centers, bounds in left, top, right, bottom order and four clockwise radii starting at top left. Each radius can reach half the shorter side. The signed distance to the face separates interior (1) and exterior. A translated shadow (2) is visible only in clear exterior. Remaining clear background is 0. A margin on both sides of each visible boundary, including equality, receives -1. Optional boolean protection also receives -1. Check the protected pixels separately if they must stay fixed. A large margin can remove a region entirely.
* **Fit directions.** Supply finite channels first and numeric spatial weights in [0, 1]. Subtract the weighted mean. At each supported site, average centered vectors in a clipped square of side twice the radius plus one, renormalizing over the available weight. Let A be the weighted second moment of the centered vectors plus ridge times identity, and B the weighted second moment after averaging. Both use weights normalized to sum to one. Rows solve Bv = score Av in descending order and are orthonormal under A. Scores measure retained energy relative to regularized input energy. Uneven neighborhoods can give scores above one. Near ties can rotate modes. Choose ridge in squared feature units. Zero support, negligible local density and insufficient numerical rank raise errors. Scores alone cannot identify a semantic feature. Projection outside the fitted region is extrapolation.
* **Review discrepancies.** Each site contributes its mean absolute channel difference. Pass one or more nonempty boolean masks as K × H × W. Overlap is allowed. Inspect the peak alongside the regional mean and area. Ties return the first xy in row order, even for zero error. Compare against appropriate references for each region and report target and preservation separately. Misregistration and outliers can dominate a peak.

## Evidence and limits

The rounded regions generalize the corner and shadow tests in VeriEdit `web_0383` B002. The smooth directions adapt the regularized eigensystem in C³-Edit `c3_0097` B016 with explicit weights and border normalization. The discrepancy check extends a local preservation diagnostic with coordinates and counts. These are isolated adaptations. [Offline tests](../../../tests/test_support.py) cover occlusion, uncertain corners, excluded samples, degenerate modes and small faults. They provide no evidence of model quality gains.

