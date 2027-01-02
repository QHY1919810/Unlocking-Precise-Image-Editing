"""Read-only surface measurements and tile aggregation for one current scene."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _real


def _pair(values, minimum):
    a = np.asarray(values)
    if (a.shape != (2,) or a.dtype.kind not in "iu" or np.any(a < minimum)
            or any(isinstance(x, (bool, np.bool_)) for x in values)):
        raise ValueError("Expected a pair of integers in range")
    return tuple(map(int, a))


def _box(a, radii):
    h, w = a.shape
    ry, rx = min(radii[0], h-1), min(radii[1], w-1)
    y, x = np.ogrid[:h, :w]
    t, b = np.maximum(y-ry, 0), np.minimum(y+ry+1, h)
    l, r = np.maximum(x-rx, 0), np.minimum(x+rx+1, w)
    s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (s[b, r]-s[t, r]-s[b, l]+s[t, l])/((b-t)*(r-l))


def _plane(tone, confidence):
    a = _real(tone)
    if a.ndim != 2:
        raise ValueError("Use a scalar H x W tone field")
    return a, _region(confidence, a.shape)


def fold_response(tone, confidence, *, inner, outer, min_support):
    """Compare two nested weighted means on a material.

    Return signed narrow-minus-broad contrast times confidence. Suppress
    a cell if either window has insufficient mean confidence.
    """
    a, m = _plane(tone, confidence)
    small, large = _pair(inner, 0), _pair(outer, 0)
    floor = _positive(min_support)
    if floor > 1 or small == large or any(i > j for i, j in zip(small, large)):
        raise ValueError("Nest distinct windows and set support in (0, 1]")

    def local(radii):
        mass = _box(m, radii)
        ok = mass >= floor
        mean = np.divide(_box(a*m, radii), mass, out=np.zeros_like(a), where=ok)
        return mean, ok

    narrow, n = local(small)
    broad, b = local(large)
    return np.where(n & b, m*(narrow-broad), 0.)


def dark_strokes(tone, region, *, peak, smooth):
    """Measure dark marks relative to a smoothed local upper envelope.

    Use a binary material mask. Positive scores are estimates of darkness,
    in the same units as tone. Zero coverage excludes samples and output.
    """
    a, m = _plane(tone, region)
    if np.any((m != 0) & (m != 1)):
        raise ValueError("Supply binary numeric region weights")
    radii = _pair(peak, 0)
    blur = _pair(smooth, 0)
    high = np.where(m > 0, a, -np.inf)
    for axis, radius in enumerate(radii):
        size = min(radius, a.shape[axis]-1)
        pads = [(0, 0), (0, 0)]
        pads[axis] = (size, size)
        padded = np.pad(high, pads, constant_values=-np.inf)
        high = np.lib.stride_tricks.sliding_window_view(
            padded, 2*size+1, axis=axis).max(axis=-1)
    numerator = _box(np.where(m > 0, high, 0.), blur)
    shade = np.divide(numerator, _box(m, blur), out=np.zeros_like(a), where=m > 0)
    return m*np.maximum(shade-a, 0.)


def merge_changes(tiles, region, *, min_weight):
    """Normalize overlapping C x H x W proposals, then apply region coverage.

    Each tile is (top, left, change, weights). Use nonnegative integer origins
    and H x W weights in [0, 1]. Return (correction, accumulated weights).
    Fail if any requested cell lacks sufficient weight.
    """
    m = _real(region)
    if m.ndim != 2 or m.min() < 0 or m.max() > 1:
        raise ValueError("Expected H x W region weights in [0, 1]")
    floor = _positive(min_weight)
    total = np.zeros_like(m)
    values = None
    for top, left, change, weights in tiles:
        y, x = _pair((top, left), 0)
        a = _features(change)
        c, h, w = a.shape
        weight = _region(weights, (h, w))
        if y+h > m.shape[0] or x+w > m.shape[1]:
            raise ValueError("A tile extends outside the grid")
        if values is None:
            values = np.zeros((c, *m.shape))
        if c != len(values):
            raise ValueError("Channel counts must agree")
        values[:, y:y+h, x:x+w] += a*weight
        total[y:y+h, x:x+w] += weight
    if values is None or np.any((m > 0) & (total < floor)):
        raise ValueError("Missing or underweighted tiles")
    return np.divide(values, total, out=np.zeros_like(values), where=m > 0)*m, total

