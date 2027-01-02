"""Scanline regions, affine cell coverage and localized reference smoothing."""
import numpy as np

from .bands import _average, _positive
from .flight import _features, _mask, _real


def section_weights(x, y, sections, *, width, fixed=None):
    """Interpolate a left and right boundary between successive scanlines.

    Supply matching H x W coordinates and N rows of (height, left, right)
    in increasing height order. Horizontal feathering uses the smaller
    signed clearance to the two boundaries. The vertical span is half-open.
    """
    x, y, s = map(_real, (x, y, sections))
    span = _positive(width)
    if x.ndim != 2 or y.shape != x.shape or s.ndim != 2 or s.shape[1] != 3 or len(s) < 2:
        raise ValueError("Use paired H x W coordinates and at least two sections")
    if np.any(np.diff(s[:, 0]) <= 0) or np.any(s[:, 1] > s[:, 2]):
        raise ValueError("Use increasing heights and ordered bounds")
    left = np.interp(y, s[:, 0], s[:, 1])
    right = np.interp(y, s[:, 0], s[:, 2])
    inside = (y >= s[0, 0]) & (y < s[-1, 0]) & ~_mask(fixed, x.shape)
    return np.where(inside, np.clip(.5+np.minimum(x-left, right-x)/span, 0, 1), 0)


def affine_coverage(mask, shape, matrix, *, samples, excluded=None, fixed=None):
    """Estimate a source mask's fraction in each transformed output cell.

    The 2 x 3 inverse affine map takes destination xy to source xy in
    corner coordinates. Each cell spans [i, i+1) on each axis. Return
    (covered fraction, valid fraction), both relative to the full cell.
    The source mask and optional exclusions are boolean. Destination
    protection zeros both fractions. Samples is the number per axis.
    """
    src = np.asarray(mask)
    dims = np.asarray(shape)
    transform = _real(matrix)
    if src.ndim != 2 or not src.size or src.dtype.kind != "b":
        raise ValueError("Use a nonempty H x W boolean source mask")
    if dims.shape != (2,) or dims.dtype.kind not in "iu" or dims.min() < 1:
        raise ValueError("Use positive integer output height and width")
    if transform.shape != (2, 3):
        raise ValueError("Use a 2 x 3 affine map")
    if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError("Use a positive integer sample count")
    h, w = map(int, dims)
    rows, cols = src.shape
    visible = ~_mask(excluded, src.shape)
    active = ~_mask(fixed, (h, w))
    covered = np.zeros((h, w))
    supported = np.zeros_like(covered)
    y, x = np.ogrid[:h, :w]
    (a, b, c), (d, e, f) = transform
    n = int(samples)
    for j in range(n):
        v = y+(j+.5)/n
        for i in range(n):
            u = x+(i+.5)/n
            sx = a*u+b*v+c
            sy = d*u+e*v+f
            valid = active & (sx >= 0) & (sy >= 0) & (sx < cols) & (sy < rows)
            # Index only in-bounds samples. Never borrow from the opposite edge.
            xx = sx[valid].astype(np.intp)
            yy = sy[valid].astype(np.intp)
            ok = visible[yy, xx]
            supported[valid] += ok
            covered[valid] += ok & src[yy, xx]
    return covered/(n*n), supported/(n*n)


def soften_reference(features, regions, *, radius, gain, fixed=None):
    """Attenuate detail in overlapping regions of one immutable reference.

    Regions are K x H x W weights in [0, 1]. Add and cap at one before
    applying gain. Return (new reference, effective strength). The clipped
    square average includes visible context outside the selected regions.
    Fixed sites are excluded from averaging and remain unchanged.
    """
    a, masks = _features(features), _features(regions)
    level = _real(gain)
    if masks.shape[1:] != a.shape[1:] or masks.min() < 0 or masks.max() > 1:
        raise ValueError("Use K x H x W weights in [0, 1] on the feature grid")
    if level.ndim or not 0 <= level <= 1:
        raise ValueError("Use a scalar gain in [0, 1]")
    valid = ~_mask(fixed, a.shape[1:])
    strength = np.minimum(masks.sum(axis=0), 1)*level*valid
    average = _average(valid.astype(float), radius)
    smoothed = average(a)
    return a+strength*(smoothed-a), strength
