"""Feature support and low-frequency priors around moving boundaries."""
import numpy as np

from .bands import _positive
from .flight import _features, _mask, _real


def static_clearance(points, *, rings=(), segments=()):
    """Return the minimum signed margin to fixed ring and line strokes.

    Use (..., 2) xy points. Rings are (cx, cy, radius, half_width) and
    segments are (x0, y0, x1, y1, half_width) with round caps.
    A negative value is inside at least one protected stroke.
    """
    p = _real(points)
    if p.shape[-1:] != (2,):
        raise ValueError("Use xy points")
    x, y = p[..., 0], p[..., 1]
    margin = np.full(x.shape, np.inf)
    for row in rings:
        cx, cy, radius, width = _real(row)
        if np.ndim(cx) or min(radius, width) <= 0:
            raise ValueError("Check ring radius and half width")
        margin = np.minimum(margin, abs(np.hypot(x-cx, y-cy) - radius) - width)
    for row in segments:
        x0, y0, x1, y1, width = _real(row)
        if np.ndim(x0) or width <= 0:
            raise ValueError("Check line coordinates and half width")
        dx, dy = x1-x0, y1-y0
        length = np.hypot(dx, dy)
        if not length:
            raise ValueError("Use distinct line endpoints")
        u, v = dx/length, dy/length
        t = np.clip((x-x0)*u + (y-y0)*v, 0, length)
        margin = np.minimum(margin, np.hypot(x-x0-u*t, y-y0-v*t) - width)
    if not np.isfinite(margin).all():
        raise ValueError("Supply at least one usable stroke")
    return margin


def directional_feather(distance, advance, *, trailing, leading, transition, fixed=None):
    """Blend two smooth edge falloffs along the direction of travel.

    Distance increases outward. Advance is a separate signed position
    increasing toward the leading edge. All intervals are (low, high).
    """
    d, s = _real(distance), _real(advance)
    if d.ndim != 2 or s.shape != d.shape:
        raise ValueError("Use matching spatial fields")

    def ramp(x, pair):
        limits = _real(pair)
        if limits.shape != (2,) or limits[0] >= limits[1]:
            raise ValueError("Supply strictly increasing endpoints")
        t = np.clip((x-limits[0])/(limits[1]-limits[0]), 0, 1)
        return t*t*(3-2*t)

    weight = ramp(s, transition)
    m = (1-weight)*(1-ramp(d, trailing)) + weight*(1-ramp(d, leading))
    return np.where(_mask(fixed, d.shape), 0., m)


def reveal_plane(features, donors, targets, *, radius, bandwidth, ridge, limit):
    """Fit local affine priors at requested cells using same-surface donors.

    Radius bounds the donor disk. Scale coordinates by bandwidth and
    normalize Gaussian weights. Regularize both slopes, then clip the
    intercept relative to the weighted mean per channel. Return a new
    feature map and supported target mask. Missing donors leave a cell
    unchanged. Use separate calls for distinct surfaces.
    """
    a = _features(features)
    shape = a.shape[1:]
    if donors is None or targets is None:
        raise ValueError("Supply two boolean masks")
    known, holes = _mask(donors, shape), _mask(targets, shape)
    if (known & holes).any():
        raise ValueError("Donors must exclude hidden sites")
    r, scale, penalty, cap = map(_positive, (radius, bandwidth, ridge, limit))
    extent = int(np.ceil(min(r, max(shape))))
    out, support = a.copy(), np.zeros(shape, bool)
    for j, i in zip(*np.nonzero(holes)):
        top, left = max(0, j-extent), max(0, i-extent)
        rows, cols = np.nonzero(known[top:j+extent+1, left:i+extent+1])
        rows, cols = rows+top, cols+left
        distance = np.hypot(rows-j, cols-i)
        keep = distance <= r
        if not keep.any():
            continue
        rows, cols = rows[keep], cols[keep]
        xy = np.column_stack((cols-i, rows-j))/scale
        cost = .5*np.sum(xy*xy, axis=1)
        w = np.exp(cost.min()-cost)
        w /= w.sum()
        samples = a[:, rows, cols].T
        center, mean = w @ xy, w @ samples
        centered = xy-center
        wt = centered.T*w
        slope = np.linalg.solve(wt @ centered + penalty*np.eye(2), wt @ (samples-mean))
        out[:, j, i] = mean - np.clip(center @ slope, -cap, cap)
        support[j, i] = True
    return out, support


def texture_moments(tone, offsets, *, radius, scale, excluded=None):
    """Return mean, raw second moment and counts per offset and cell.

    Use a scalar field and integer (dx, dy) pairs. For each center compare
    to its neighbor at +offset. Pool |difference|/(|difference|+scale)
    over valid pair centers in a clipped square. Return K x H x W arrays.
    Excluded cells cannot be either endpoint or receive a result.
    """
    a, steps = _real(tone), np.asarray(offsets)
    if (a.ndim != 2 or steps.ndim != 2 or steps.shape[1] != 2 or not len(steps)
            or steps.dtype.kind not in 'iu' or np.any((steps == 0).all(axis=1))):
        raise ValueError("Use a plane and nonzero integer offsets")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Use a nonnegative integer pooling radius")
    h, w = a.shape
    r, s = min(int(radius), max(h, w)), _positive(scale)
    allowed = ~_mask(excluded, a.shape)
    y, x = np.ogrid[:h, :w]

    def box(values):
        prefix = np.pad(values.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        l, t = (x-r).clip(0), (y-r).clip(0)
        b, u = (y+r+1).clip(0, h), (x+r+1).clip(0, w)
        return prefix[b, u] - prefix[t, u] - prefix[b, l] + prefix[t, l]

    means = np.zeros((len(steps), h, w))
    squares = np.zeros_like(means)
    counts = np.zeros(means.shape, dtype=np.intp)
    for k, step in enumerate(steps):
        dx, dy = map(int, step)
        if abs(dx) >= w or abs(dy) >= h:
            continue
        j, i = y+dy, x+dx
        valid = allowed & (i >= 0) & (i < w) & (j >= 0) & (j < h)
        j, i = j.clip(0, h-1), i.clip(0, w-1)
        valid &= allowed[j, i]
        delta = np.abs(np.subtract(a, a[j, i], out=np.zeros_like(a), where=valid))
        soft = delta/(delta+s)
        n = counts[k] = box(valid)*allowed
        np.divide(box(soft), n, out=means[k], where=n > 0)
        np.divide(box(soft*soft), n, out=squares[k], where=n > 0)
    return means, squares, counts
