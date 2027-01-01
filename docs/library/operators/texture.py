"""Sample multiscale scalar fields consistently across overlapping crops."""
import numpy as np


def _real(a):
    values = np.asarray(a)
    if values.dtype.kind not in "iuf" or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite real values")
    return values.astype(np.float64, copy=False)


def _indices(values, count):
    try:
        items = tuple(values)
    except TypeError as exc:
        raise ValueError("Expected a sequence of integer coordinates") from exc
    if len(items) != count or any(isinstance(v, (bool, np.bool_)) or
                                  not isinstance(v, (int, np.integer)) for v in items):
        raise ValueError("Expected integer grid dimensions or bounds")
    return tuple(map(int, items))


def _taps(first, stop, canvas, size):
    # Half-pixel centers and Keys cubic convolution with a = -0.75.
    u = (np.arange(first, stop, dtype=float) + .5) * (size / canvas) - .5
    p = np.floor(u).astype(np.int64)
    t = u-p
    indices = (p[None, :] + np.arange(-1, 3)[:, None]).clip(0, size-1)
    weights = np.stack((-.75*t*(1-t)**2,
                        1 - 2.25*t**2 + 1.25*t**3,
                        1 - 2.25*(1-t)**2 + 1.25*(1-t)**3,
                        -.75*(1-t)*t**2))
    return indices, weights


def shared_texture(levels, gains, canvas, box):
    """Sample a weighted sum of 2-D fields in one global coordinate system.

    canvas is (height, width). box is (left, top, right, bottom) with
    exclusive upper bounds. No full size canvas is allocated. Reuse the
    same levels, gains and canvas for each crop of the current scene.
    """
    height, width = _indices(canvas, 2)
    left, top, right, bottom = _indices(box, 4)
    if max(height, width) > 2**52:
        raise ValueError("Grid too large for half-pixel coordinates")
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("The requested nonempty box must be inside the canvas")
    fields = tuple(levels)
    gains = _real(gains)
    if gains.shape != (len(fields),):
        raise ValueError("Supply one gain per field")
    result = np.zeros((bottom-top, right-left))
    for field, gain in zip(fields, gains):
        values = _real(field)
        if values.ndim != 2:
            raise ValueError("Each field must be a nonempty 2-D array")
        iy, wy = _taps(top, bottom, height, values.shape[0])
        ix, wx = _taps(left, right, width, values.shape[1])
        for y, dy in zip(iy, wy):
            row = np.zeros_like(result)
            for x, dx in zip(ix, wx):
                row += values[y[:, None], x] * dx
            result += row * dy[:, None] * gain
    return result


def texture_weights(field, eligibility, *, threshold, slope, floor=0.0):
    """Convert a scalar field to bounded spatial strengths for an edit.

    eligibility in [0, 1] is the upper bound at each site. A zero excludes
    the site even with a nonzero floor. The floor is a fraction of that bound.
    """
    a = _real(field)
    m = np.asarray(eligibility)
    m = m.astype(float) if m.dtype.kind == "b" else _real(m)
    if a.ndim != 2 or a.shape != m.shape or np.any((m < 0) | (m > 1)):
        raise ValueError("Use a matching 2-D eligibility map in [0, 1]")
    threshold, slope, floor = map(_real, (threshold, slope, floor))
    if any(v.ndim for v in (threshold, slope, floor)) or slope <= 0 or not 0 <= floor <= 1:
        raise ValueError("Use scalar parameters, positive slope and a floor in [0, 1]")
    with np.errstate(over="ignore", under="ignore"):
        z = (a-threshold)*slope
        e = np.exp(-np.abs(z))
    sigmoid = np.where(z < 0, e/(1+e), 1/(1+e))
    return m * (floor + (1-floor)*sigmoid)
