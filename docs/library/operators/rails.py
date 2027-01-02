"""Support for narrow features and separable changes of scale on feature grids."""
import numpy as np

from .bands import _positive
from .flight import _features, _mask, _real, sample_visible


def _size(shape):
    a = np.asarray(shape)
    if a.shape != (2,) or a.dtype.kind not in 'iu' or a.min() < 1:
        raise ValueError("Use a positive integer (height, width)")
    return tuple(map(int, a))


def path_weights(shape, vertices, *, radius, feather, expand=False, fixed=None):
    """Cover a polyline with round joins and optional one-cell dilation.

    Vertices are (x, y) pixel centers. Coverage is full through radius
    and falls linearly to zero over feather. Locked cells cannot seed
    dilation and stay zero. Expansion uses a nonperiodic 3 x 3 maximum.
    """
    h, w = _size(shape)
    points = _real(vertices)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("Supply at least two points")
    if not isinstance(expand, (bool, np.bool_)):
        raise ValueError("Use a boolean expansion flag")
    r, f = _positive(radius), _positive(feather)
    locked = _mask(fixed, (h, w))
    y, x = np.ogrid[:h, :w]
    weights = np.zeros((h, w))
    for (x0, y0), (dx, dy) in zip(points, np.diff(points, axis=0)):
        length = np.hypot(dx, dy)
        if length == 0:
            raise ValueError("Consecutive vertices must differ")
        u, v = dx / length, dy / length
        along = np.clip((x - x0)*u + (y - y0)*v, 0, length)
        distance = np.hypot(x - x0 - along*u, y - y0 - along*v)
        weights = np.maximum(weights, np.clip(1 - (distance - r)/f, 0, 1))
    weights[locked] = 0
    if expand:
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(weights, 1), (3, 3))
        weights = windows.max(axis=(-2, -1))
        weights[locked] = 0
    return weights


def axial_average(features, endpoints, offsets, *, radius, feather,
                  transverse_scale=1.0, fixed=None, excluded=None):
    """Average along a straight shaft while retaining signed lateral position.

    Offsets are distances along the unit tangent. Pin samples to the
    endpoint interval. Return blended C x H x W features and counts of
    usable offsets per cell. Repeated endpoint samples count separately.
    """
    a = _features(features)
    shape = a.shape[1:]
    ends, steps = _real(endpoints), _real(offsets)
    if ends.shape != (2, 2) or steps.ndim != 1:
        raise ValueError("Use two xy endpoints and a vector of offsets")
    scale = _positive(transverse_scale)
    lock = _mask(fixed, shape)
    hidden = lock | _mask(excluded, shape)
    m = path_weights(shape, ends, radius=radius, feather=feather, fixed=lock)
    dx, dy = ends[1] - ends[0]
    length = np.hypot(dx, dy)
    u, v = dx / length, dy / length
    x0, y0 = ends[0]
    y, x = np.ogrid[:shape[0], :shape[1]]
    along = (x - x0)*u + (y - y0)*v
    side = ((y - y0)*u - (x - x0)*v)*scale
    total = np.zeros_like(a)
    count = np.zeros(shape, dtype=np.intp)
    for step in steps:
        t = np.clip(along + step, 0, length)
        xy = np.stack((x0 + t*u - side*v, y0 + t*v + side*u), axis=-1)
        values, ok = sample_visible(a, xy, fixed=m == 0, occluded=hidden)
        total += np.where(ok, values, 0)
        count += ok
    mean = np.divide(total, count, out=a.copy(), where=count > 0)
    return a + m*(mean - a), count


def knot_grid(shape, x_pairs, y_pairs, *, inverse=False):
    """Return source xy and an edge-clamping mask for a separable warp.

    Each axis uses (destination edge, source edge) pairs spanning [0, size].
    The input and output maps have equal dimensions. Pixel center i is at
    edge coordinate i + 0.5. Swap both sets of knots for the inverse.
    """
    h, w = _size(shape)
    if not isinstance(inverse, (bool, np.bool_)):
        raise ValueError("Use a boolean inverse flag")

    def axis(pairs, size):
        p = _real(pairs)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
            raise ValueError("Expected paired edge coordinates")
        if (p[0] != 0).any() or (p[-1] != size).any() or (np.diff(p, axis=0) <= 0).any():
            raise ValueError("Knots must increase strictly and span both axes")
        left, right = p.T[::-1] if inverse else p.T
        raw = np.interp(np.arange(size) + 0.5, left, right) - 0.5
        clipped = raw.clip(0, size - 1)
        return clipped, clipped != raw

    x, cx = axis(x_pairs, w)
    y, cy = axis(y_pairs, h)
    return np.stack(np.meshgrid(x, y), axis=-1), cx[None, :] | cy[:, None]
