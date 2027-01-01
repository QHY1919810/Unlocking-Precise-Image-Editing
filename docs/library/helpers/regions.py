"""Measure repeated rows and limit an edit to unprotected foreground pixels.

NumPy only. The caller supplies current-image geometry. These functions return
coordinates and masks without sampling an image or modifying any input.
"""
import numpy as np


def _array(value):
    a = np.asarray(value)
    if not a.size or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Use nonempty arrays of finite real numbers")
    return a.astype(np.float64, copy=False)


def reflected_rows(x, y, baseline, pitch, offset, left, width, drift):
    """Return row index, signed distance from its baseline and folded column.

    At each x row zero starts offset pixels above baseline. The next row
    begins pitch pixels lower. Each row shifts the reference by drift before
    reflection into the closed interval [left, left + width]. Supply broadcastable
    x, y, baseline and pitch arrays. The four remaining arguments are scalars.
    """
    params = _array([offset, left, width, drift])
    if params.shape != (4,):
        raise ValueError("Use scalar offset, left, width and drift")
    offset, left, width, drift = params
    x, y, baseline, pitch = np.broadcast_arrays(*map(_array, (x, y, baseline, pitch)))
    if width <= 0 or np.any(pitch <= 0):
        raise ValueError("Row pitch and reference width must be positive")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            distance = y - baseline
            row = np.floor((distance + offset) / pitch)
            if np.any(np.abs(row) >= 2**53):
                raise ValueError("Row index exceeds exact integer precision")
            phase = distance - row * pitch
            folded = np.remainder(x - left + row * drift, 2 * width)
            column = left + np.minimum(folded, 2 * width - folded)
    except FloatingPointError as exc:
        raise ValueError("Geometry exceeds numerical range") from exc
    return row.astype(np.int64), phase, column


def cutout_support(foreground, radius_squared, protected):
    """Intersect foreground with a strict unit contour and exclude protected pixels.

    Both masks must be boolean. The contour is a nonnegative scalar field
    on the same 2D grid, for example the result of recolor.ellipse.
    """
    fg, keep = np.asarray(foreground), np.asarray(protected)
    radius = _array(radius_squared)
    if fg.dtype.kind != "b" or keep.dtype.kind != "b":
        raise ValueError("Use boolean foreground and protection masks")
    if fg.ndim != 2 or fg.shape != keep.shape or fg.shape != radius.shape:
        raise ValueError("All inputs must share one 2D grid")
    if (radius < 0).any():
        raise ValueError("Squared radii must be nonnegative")
    return fg & (radius < 1) & ~keep

