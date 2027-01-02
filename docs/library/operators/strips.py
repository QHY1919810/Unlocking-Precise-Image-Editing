"""Estimate exposed tone from side strips and inspect detail along a curve."""
import numpy as np

from .flight import _features, _mask, _real


def side_prior(features, left, right, targets, *, minimum, smooth=False, fixed=None):
    """Interpolate between strip means at their mean column coordinates.

    Supply C x H x W features and boolean H x W masks. Only original
    donors contribute. Return a copy with the prior and a support mask.
    Rows with too few samples or interleaved sides are unavailable.
    """
    a = _features(features)
    shape = a.shape[1:]
    if (isinstance(minimum, bool) or not isinstance(minimum, (int, np.integer))
            or minimum < 1 or not isinstance(smooth, (bool, np.bool_))):
        raise ValueError("Use a positive minimum count and a boolean smoothing flag")
    if any(m is None for m in (left, right, targets)):
        raise ValueError("Specify both sides and the target mask")
    lock = _mask(fixed, shape)
    holes = _mask(targets, shape)
    x = np.arange(shape[1])
    l, r = (_mask(side, shape) & ~(holes | lock) for side in (left, right))
    lo = np.where(l, x, -1).max(axis=1)
    hi = np.where(r, x, shape[1]).min(axis=1)
    valid = (lo < hi) & (l.sum(axis=1) >= minimum) & (r.sum(axis=1) >= minimum)

    def strip(mask):
        n = np.maximum(1, mask.sum(axis=1))
        center = (mask * x).sum(axis=1) / n
        mean = (a * mask).sum(axis=2) / n
        values = np.vstack((center, mean))
        if smooth:
            middle = valid[:-2] & valid[1:-1] & valid[2:]
            filtered = .25*values[:, :-2] + .5*values[:, 1:-1] + .25*values[:, 2:]
            values[:, 1:-1] = np.where(middle, filtered, values[:, 1:-1])
        return values[0], values[1:]

    u, start = strip(l)
    v, end = strip(r)
    inside = (x > lo[:, None]) & (x < hi[:, None])
    inside &= (x > u[:, None]) & (x < v[:, None])
    support = holes & ~lock & valid[:, None] & inside
    row, col = np.nonzero(support)
    mix = (col - u[row]) / (v[row] - u[row])
    out = a.copy()
    out[:, row, col] = (1-mix)*start[:, row] + mix*end[:, row]
    return out, support


def band_stats(tone, depth, intervals, *, excluded=None):
    """Return counts, means and population deviations in half-open bands.

    Supply H x W tone and signed depth fields and N x 2 interval limits.
    Independent intervals may overlap. Empty intervals return zero samples
    and NaN for both statistics.
    """
    a, z, bands = _real(tone), _real(depth), _real(intervals)
    if a.ndim != 2 or z.shape != a.shape:
        raise ValueError("Match the two spatial fields")
    if bands.ndim != 2 or bands.shape[1] != 2 or (bands[:, 0] >= bands[:, 1]).any():
        raise ValueError("Supply increasing bounds for each band")
    valid = ~_mask(excluded, a.shape)
    counts = np.zeros(len(bands), dtype=np.int64)
    mean = np.full(len(bands), np.nan)
    std = np.full(len(bands), np.nan)
    for i, (near, far) in enumerate(bands):
        samples = a[valid & (z >= near) & (z < far)]
        counts[i] = samples.size
        if samples.size:
            mean[i], std[i] = samples.mean(), samples.std()
    return counts, mean, std
