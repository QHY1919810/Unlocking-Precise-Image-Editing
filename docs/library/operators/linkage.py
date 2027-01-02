"""Move joined parts in one scene's C x H x W feature grid.

Coordinates are (x, y) at cell centers. All inputs are supplied by the caller.
The operators perform no image I/O or model calls.
"""
import numpy as np

from .flight import _features, _mask, _real, sample_visible


def _index(n):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError("Expected an integer")
    return int(n)


def _coverage(distance, radius, feather):
    r, f = _real(radius), _real(feather)
    if r.ndim or f.ndim or r <= 0 or f < 0:
        raise ValueError("Use a positive radius and a nonnegative feather width")
    if f == 0:
        return (distance <= r).astype(float)
    return np.clip(.5 + (r - distance) / f, 0, 1)


def _frame(endpoints):
    p = _real(endpoints)
    if p.shape != (2, 2):
        raise ValueError("Supply two (x, y) endpoints")
    dx, dy = p[1] - p[0]
    length = np.hypot(dx, dy)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Each link needs two distinct finite endpoints")
    return p[0], length, dx/length, dy/length


def link_grid(shape, source, target, *, radius, feather=0):
    """Inverse sampling coordinates and coverage for one round-ended link.

    The centerline stretches between corresponding endpoints. Transverse
    distances and the portions beyond either endpoint retain their scale.
    """
    if np.shape(shape) != (2,):
        raise ValueError("Use (height, width)")
    h, w = map(_index, shape)
    if min(h, w) < 1:
        raise ValueError("Expected a positive grid shape")
    origin, old_length, ux, uy = _frame(source)
    start, length, vx, vy = _frame(target)
    y, x = np.ogrid[:h, :w]
    x, y = x-start[0], y-start[1]
    along = x*vx + y*vy
    normal = y*vx - x*vy
    inside = np.clip(along, 0, length)
    beyond = along - inside
    alpha = _coverage(np.hypot(normal, beyond), radius, feather)
    # A round trip through the local basis can turn an integer sample into
    # a tiny interpolation with a protected neighbor. Keep translations exact.
    shift = _real(source) - _real(target)
    if np.array_equal(shift[0], shift[1]):
        gy, gx = np.indices((h, w), dtype=float)
        return np.stack((gx+shift[0, 0], gy+shift[0, 1]), axis=-1), alpha
    position = (inside / length)*old_length + beyond
    sx = origin[0] + ux*position - uy*normal
    sy = origin[1] + uy*position + ux*normal
    return np.stack((sx, sy), axis=-1), alpha


def fill_vacancies(features, vacant, *, steps, protected=None):
    """Propagate neighboring features into holes, one grid shell per step.

    Return a copy and a boolean mask of unresolved holes. Protected cells
    are neither writable nor donors. Edges never wrap to the opposite side.
    """
    a = _features(features)
    shape = a.shape[1:]
    guard = _mask(protected, shape)
    holes = _mask(vacant, shape) & ~guard
    count = _index(steps)
    if count < 0:
        raise ValueError("Use a nonnegative number of steps")
    out = a.copy()
    for _ in range(count):
        if not holes.any():
            break
        known = ~(holes | guard)
        values = np.where(known, out, 0)
        total = np.zeros_like(a)
        weight = np.zeros(shape, dtype=np.uint8)
        for axis in (0, 1):
            for src, dst in ((slice(1, None), slice(None, -1)),
                             (slice(None, -1), slice(1, None))):
                s = (src, slice(None)) if axis == 0 else (slice(None), src)
                d = (dst, slice(None)) if axis == 0 else (slice(None), dst)
                weight[d] += known[s]
                total[(slice(None),) + d] += values[(slice(None),) + s]
        ready = holes & (weight > 0)
        if not ready.any():
            break
        out[:, ready] = total[:, ready] / weight[ready]
        holes[ready] = False
    return out, holes


def move_linkage(features, source, target, links, *, vacant, steps,
                 joints=(), protected=None, feather=0):
    """Move connected links and optional circular joints from a single source.

    source and target are matching N x 2 arrays of anchors. Supply links
    as (start_index, end_index, radius) and joints as (index, radius).
    Paint links in order, then joints, always reading the original features.
    Return the result and a mask of locations needing inspection.
    """
    a = _features(features)
    p, q = _real(source), _real(target)
    if p.ndim != 2 or p.shape[1] != 2 or q.shape != p.shape:
        raise ValueError("Use matching N x 2 anchors")
    shape = a.shape[1:]
    guard = _mask(protected, shape)
    out, pending = fill_vacancies(a, vacant, steps=steps, protected=guard)

    def anchor(i):
        k = _index(i)
        if not 0 <= k < len(p):
            raise ValueError("Anchor index out of range")
        return k

    def paint(grid, alpha):
        # Require every contributing tap to be visible. Do not import a
        # protected foreground object into an exposed part of a link.
        active = (alpha > 0) & ~guard
        sampled, valid = sample_visible(stack, grid, fixed=~active)
        supported = valid & (sampled[-1] == 0)
        pending[active & ~supported] = True
        pending[supported & (alpha == 1)] = False
        blend = alpha[supported]
        out[:, supported] = ((1-blend)*out[:, supported]
                             + blend*sampled[:-1, supported])

    stack = np.concatenate((a, guard[None]))
    for i, j, radius in links:
        pair = [anchor(i), anchor(j)]
        paint(*link_grid(shape, p[pair], q[pair], radius=radius, feather=feather))
    y, x = np.ogrid[:shape[0], :shape[1]]
    for i, radius in joints:
        k = anchor(i)
        dx, dy = p[k]-q[k]
        alpha = _coverage(np.hypot(x-q[k, 0], y-q[k, 1]), radius, feather)
        paint(np.stack(np.broadcast_arrays(x+dx, y+dy), axis=-1), alpha)
    return out, pending
