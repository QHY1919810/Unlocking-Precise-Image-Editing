"""Localized corrections and motion diagnostics on current-scene features."""
import numpy as np

from .bands import _average, _positive, _region
from .flight import _features, _mask, _real


def _anchor(a, sample, region, fixed):
    shape = a.shape[1:]
    lock = _mask(fixed, shape)
    w = np.where(lock, 0, _region(sample, shape))
    if not w.any():
        raise ValueError("Choose a visible reference sample")
    w = w/w.max()
    center = np.einsum("chw,hw->c", a, w/w.sum())
    return center, np.where(lock, 0, _region(region, shape))


def spill_delta(change, sample, region, *, allowance, limit, floor, fixed=None):
    """Subtract only an excess response along a sampled change vector.

    Return (additive correction, removed coefficient, sample mean).
    Coefficients are relative to the mean vector. The floor is a lower
    bound on its squared norm in the projection denominator.
    """
    a = _features(change)
    v, gain = _anchor(a, sample, region, fixed)
    threshold = _real(allowance)
    if threshold.ndim or threshold < 0:
        raise ValueError("Use a nonnegative scalar allowance")
    scale = max(float(v@v), _positive(floor))
    score = np.einsum("chw,c->hw", a, v)/scale
    excess = gain*np.clip(score-threshold, 0, _positive(limit))
    return -v[:, None, None]*excess, excess, v


def anchored_residual(initial, current, sample, region, *, limit, fixed=None):
    """Remove a spatial bias estimated once from an earlier residual.

    Return (weighted componentwise clipped difference, reference vector).
    Keep the original initial map and sample fixed across later updates.
    The sample and application weights need not coincide.
    """
    a, b = _features(initial), _features(current)
    if a.shape != b.shape:
        raise ValueError("Use matching C x H x W features")
    bias, gain = _anchor(a, sample, region, fixed)
    cap = _positive(limit)
    return gain*np.clip(b-bias[:, None, None], -cap, cap), bias


def polygon_coverage(x, y, vertices, *, width, boundary=.5, fixed=None):
    """Linear feathering from signed distance to one simple polygon.

    Supply matching H x W coordinate fields and ordered xy vertices.
    The closing vertex is optional. Width is the full ramp span in
    coordinate units. Boundary is the desired weight on the contour.
    """
    x, y, points = map(_real, (x, y, vertices))
    ramp, level = _positive(width), _real(boundary)
    if x.ndim != 2 or x.shape != y.shape or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Use H x W coordinates and N x 2 vertices")
    if level.ndim or not 0 <= level <= 1:
        raise ValueError("Use a boundary value in [0, 1]")
    if np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 3:
        raise ValueError("Use at least three polygon vertices")
    following = np.roll(points, -1, axis=0)
    edges = following-points
    local = points-points[0]
    area2 = np.sum(local[:, 0]*edges[:, 1]-local[:, 1]*edges[:, 0])
    if area2 == 0 or np.any((edges == 0).all(axis=1)):
        raise ValueError("Avoid zero area and repeated adjacent vertices")
    distance = np.full_like(x, np.inf)
    inside = np.zeros(x.shape, dtype=bool)
    for (a, b), (_, end_y), (dx, dy) in zip(points, following, edges):
        u, v = x-a, y-b
        t = np.clip((u*dx+v*dy)/(dx*dx+dy*dy), 0, 1)
        np.minimum(distance, np.hypot(u-t*dx, v-t*dy), out=distance)
        if dy != 0:
            inside ^= ((b > y) != (end_y > y)) & (u < v*(dx/dy))
    field = np.clip(level+np.where(inside, distance, -distance)/ramp, 0, 1)
    field[_mask(fixed, x.shape)] = 0
    return field


def midpoint_residual(before, after, flow, *, damping, excluded=None):
    """Measure first-order motion error using a midpoint spatial gradient.

    Flow is H x W x 2 forward displacement in grid units (right, down).
    Damping is a nonnegative scalar or H x W map. Excluded sites return
    zero and contribute to neither differences nor local averages.
    """
    a, b = _features(before), _features(after)
    shape = a.shape[1:]
    v, rate = _real(flow), _real(damping)
    if a.shape != b.shape or v.shape != shape+(2,):
        raise ValueError("Use paired C x H x W features and H x W x 2 displacements")
    if rate.shape not in ((), shape) or rate.min() < 0:
        raise ValueError("Use nonnegative scalar or H x W damping")
    valid = ~_mask(excluded, shape)
    mid = np.where(valid, .5*a+.5*b, 0)
    delta = np.subtract(b, a, out=np.zeros_like(a), where=valid)
    for axis in (1, 0):
        # Each valid pair contributes to the centered difference at both
        # ends. Missing neighbors repeat the center, including at borders.
        lo, hi = [slice(None)]*2, [slice(None)]*2
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        step = .5*(mid[(slice(None),)+hi]-mid[(slice(None),)+lo])*(valid[lo] & valid[hi])
        delta[(slice(None),)+lo] += step*v[lo][..., 1-axis]
        delta[(slice(None),)+hi] += step*v[hi][..., 1-axis]
    local = _average(valid.astype(float), 1)(mid)
    return delta+rate*(mid-local)

