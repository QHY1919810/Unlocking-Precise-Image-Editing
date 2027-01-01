"""Bounded feature corrections and coverage maps with nonperiodic edges."""
import numpy as np

from .flight import _features, _real


def _weights(a):
    m = np.asarray(a)
    m = m.astype(float) if m.dtype.kind == "b" else _real(m)
    if m.ndim != 2 or not m.size or np.any((m < 0) | (m > 1)):
        raise ValueError("Expected nonempty H x W weights in [0, 1]")
    return m


def _integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("Expected an integer grid distance")
    return int(value)


def _lines(features, region, direction):
    a, m = _features(features), _weights(region)
    if a.shape[1:] != m.shape:
        raise ValueError("Region and features must share a spatial grid")
    if direction == "rows":
        return a, m
    if direction == "columns":
        return a.swapaxes(1, 2), m.T
    raise ValueError("Direction must be 'rows' or 'columns'")


def paired_detail(features, region, *, direction, distance, gain, limit):
    """Return a signed correction from two symmetric neighbors.

    A zero region weight anywhere along the pair's span blocks the update.
    Missing neighbors at image boundaries also block it. The absolute
    correction per channel is bounded by the center weight times limit.
    """
    a, m = _lines(features, region, direction)
    d = _integer(distance)
    g, cap = _real(gain), _real(limit)
    if d < 1 or g.ndim or cap.ndim or cap <= 0:
        raise ValueError("Use positive distance, scalar gain and positive limit")
    out = np.zeros_like(a)
    if 2*d < m.shape[1]:
        blocked = np.pad(np.cumsum(m == 0, axis=1), ((0, 0), (1, 0)))
        valid = blocked[:, 2*d+1:] == blocked[:, :-2*d-1]
        residual = a[:, :, d:-d] - (.5*a[:, :, :-2*d] + .5*a[:, :, 2*d:])
        out[:, :, d:-d] = valid * m[:, d:-d] * np.clip(g*residual, -cap, cap)
    return out if direction == "rows" else out.swapaxes(1, 2)


def strip_smoothing(features, region, *, direction, radius):
    """Return a correction toward a local weighted mean along one axis.

    Each zero in the mask splits a line into independent segments. A soft
    weight controls both the sample's contribution and its own update.
    Add the correction once to obtain the smoothed features.
    """
    a, m = _lines(features, region, direction)
    r = _integer(radius)
    if r < 1:
        raise ValueError("Use a positive smoothing radius")
    total = m.copy()
    delta = np.zeros_like(a)
    connected = m > 0
    for d in range(1, min(r+1, m.shape[1])):
        connected = connected[:, :-1] & connected[:, 1:]
        left = connected * m[:, :-d]
        right = connected * m[:, d:]
        difference = np.subtract(a[:, :, d:], a[:, :, :-d],
                                 out=np.zeros_like(a[:, :, d:]), where=connected)
        delta[:, :, :-d] += difference * right
        delta[:, :, d:] -= difference * left
        total[:, :-d] += right
        total[:, d:] += left
    out = np.divide(delta, total, out=delta, where=total > 0) * m
    return out if direction == "rows" else out.swapaxes(1, 2)


def offset_shadow(coverage, receiver, *, offset, radius):
    """Shift a silhouette by integer (dx, dy), blur and exclude the object.

    Positive offsets point right and down. Coverage shifted off the grid
    is discarded before the box blur. The exterior contributes zero.
    Returns H x W strengths in [0, 1], without modifying the input arrays.
    """
    a, target = _weights(coverage), _weights(receiver)
    if a.shape != target.shape:
        raise ValueError("Coverage and receiver must have the same shape")
    if np.shape(offset) != (2,):
        raise ValueError("Supply a pair of integer offsets (dx, dy)")
    dx, dy = map(_integer, offset)
    r = _integer(radius)
    if r < 0:
        raise ValueError("Use a nonnegative blur radius")
    h, w = a.shape
    shifted = np.zeros_like(a)
    if abs(dx) >= w or abs(dy) >= h:
        return shifted
    y0, y1 = max(dy, 0), min(h, h+dy)
    x0, x1 = max(dx, 0), min(w, w+dx)
    shifted[y0:y1, x0:x1] = a[y0-dy:y1-dy, x0-dx:x1-dx]
    if r:
        span = min(r, max(h, w))
        integral = np.pad(shifted.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        y, x = np.ogrid[:h, :w]
        top, bottom = np.maximum(y-span, 0), np.minimum(y+span+1, h)
        left, right = np.maximum(x-span, 0), np.minimum(x+span+1, w)
        sums = (integral[bottom, right] - integral[top, right]
                - integral[bottom, left] + integral[top, left])
        shifted = np.clip(sums * (1 / (2*r+1)**2), 0, 1)
    return shifted * (1-a) * target
