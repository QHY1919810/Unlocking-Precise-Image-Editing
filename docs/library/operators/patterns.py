"""Pattern diagnostics and a bounded feature correction for fine markings."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _mask, _real


def frequency_moments(features, frequencies, *, origin, background, weights=None):
    """Return normalized complex coefficients on arbitrary 2-D frequencies.

    Use K rows of (kx, ky) in radians per grid cell, an (x, y) origin,
    a C-vector background and optional H x W weights. The phase convention
    is positive. The result is C x K. Zero weight excludes a sample.
    """
    a = _features(features)
    c, h, w = a.shape
    freq, center, bg = map(_real, (frequencies, origin, background))
    if freq.ndim != 2 or freq.shape[1] != 2 or center.shape != (2,) or bg.shape != (c,):
        raise ValueError("Check frequency pairs, origin and channel count")
    m = np.ones((h, w)) if weights is None else _region(weights, (h, w))
    if not m.any():
        raise ValueError("Supply positive support")
    values = np.subtract(a, bg[:, None, None], out=np.zeros_like(a), where=m > 0)
    values *= m / m.sum()
    x, y = np.arange(w) - center[0], np.arange(h) - center[1]
    result = np.empty((c, len(freq)), complex)
    for start in range(0, len(freq), 64):
        part = slice(start, start+64)
        kx, ky = freq[part].T
        cols = np.exp(1j*kx[:, None]*x)
        rows = np.exp(1j*ky[:, None]*y)
        result[:, part] = np.einsum('chw,kw,kh->ck', values, cols, rows, optimize=True)
    return result


def point_contrast(tone, *, excluded=None):
    """Measure isolated light or dark points against all four neighbors.

    Return a signed margin and a boolean support mask. Positive means a
    strict maximum, negative a strict minimum. Ties and non-extrema have
    zero margin. An incomplete cross is unsupported.
    """
    a = _real(tone)
    if a.ndim != 2:
        raise ValueError("Use a scalar H x W field")
    keep = ~_mask(excluded, a.shape)
    valid = np.zeros_like(keep)
    mid = np.s_[1:-1, 1:-1]
    sides = (np.s_[1:-1, :-2], np.s_[1:-1, 2:], np.s_[:-2, 1:-1], np.s_[2:, 1:-1])
    valid[mid] = keep[mid]
    for side in sides:
        valid[mid] &= keep[side]
    diffs = [np.subtract(a[mid], a[side], out=np.zeros_like(a[mid]), where=valid[mid])
             for side in sides]
    margin = np.zeros_like(a)
    margin[mid] = np.maximum(0, np.minimum.reduce(diffs)) + np.minimum(0, np.maximum.reduce(diffs))
    return margin, valid


def ink_projection(features, residual, mark, surround, region, *, ridge, limit):
    """Isolate centered residuals along the contrast of two reference regions.

    Supply C x H x W feature and residual maps, and three H x W weight
    maps. Return a correction and the regularized direction. The caller
    determines the sign of the residual and any subsequent update gain.
    """
    a, r = _features(features), _features(residual)
    if a.shape != r.shape:
        raise ValueError("Use matching feature and residual grids")
    pen, cap = _positive(ridge), _positive(limit)
    fg, bg, target = (_region(m, a.shape[1:]) for m in (mark, surround, region))
    if not fg.any() or not bg.any() or not target.any() or np.any((fg > 0) & (bg > 0)):
        raise ValueError("Require disjoint samples and nonempty support")

    def mean(v, m):
        return (v * (m/m.sum())).sum((1, 2))

    contrast = mean(a, fg) - mean(a, bg)
    direction = contrast / np.sqrt(contrast @ contrast + pen)
    centered = np.subtract(r, mean(r, target)[:, None, None],
                           out=np.zeros_like(r), where=target > 0)
    along = np.einsum('c,chw->hw', direction, centered)
    return direction[:, None, None] * (target * np.clip(along, -cap, cap)), direction
