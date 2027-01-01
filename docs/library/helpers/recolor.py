"""NumPy diagnostics for local recoloring on registered RGB arrays.

All geometry and target colors come from the caller. Nothing is written back.
"""

import numpy as np


def _real(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a.astype(np.float64, copy=False)


def _masks(*values):
    masks = tuple(np.asarray(v) for v in values)
    if any(m.dtype.kind != "b" or m.shape != masks[0].shape
           or m.ndim != 2 or not m.size for m in masks):
        raise ValueError("Use nonempty boolean masks on the same 2D grid")
    return masks


def ellipse(x, y, cx, cy, rx, ry, slope=0):
    """Return squared relative radius with a vertical shear about the center.

    For pixel grids use y, x = np.ogrid[:height, :width].
    The center line through (cx, cy) changes by slope in y per unit of x.
    """
    geometry = _real([cx, cy, rx, ry, slope], "geometry")
    if geometry.shape != (5,) or rx <= 0 or ry <= 0:
        raise ValueError("Use scalar geometry and positive radii")
    cx, cy, rx, ry, slope = geometry
    dx = _real(x, "x") - cx
    dy = _real(y, "y") - cy - slope * dx
    return (dx / rx) ** 2 + (dy / ry) ** 2


def guard_weights(region, points, glints, region_gain, point_gain, glint_gain):
    """Build a preservation weight map. Gains add where masks overlap."""
    region, points, glints = _masks(region, points, glints)
    gains = _real([region_gain, point_gain, glint_gain], "gains")
    if gains.shape != (3,) or (gains < 0).any():
        raise ValueError("Supply three nonnegative scalar gains")
    return 1.0 + gains[0] * region + gains[1] * points + gains[2] * glints


def iris_terms(source, prediction, iris, pupil, glint, target_rg, target_rb):
    """Measure color, tone and preservation errors separately.

    Images have shape (height, width, 3) on the same RGB scale. Target gaps
    are desired R-G and R-B values, each a scalar or a per-pixel map.
    Pupil and glint are disjoint and always protected, even outside the iris.
    The returned arrays contain zero outside each term's support.
    """
    iris, pupil, glint = _masks(iris, pupil, glint)
    if (pupil & glint).any():
        raise ValueError("Pupil and glint must not overlap")
    src = _real(source, "source")
    pred = _real(prediction, "prediction")
    if src.shape != iris.shape + (3,) or pred.shape != src.shape:
        raise ValueError("Use two aligned RGB images matching the masks")
    rg, rb = _real(target_rg, "target_rg"), _real(target_rb, "target_rb")
    if any(gap.shape not in ((), iris.shape) for gap in (rg, rb)):
        raise ValueError("Each target must be a scalar or match the mask grid")
    editable = iris & ~(pupil | glint)
    if not editable.any():
        raise ValueError("No editable iris pixels remain")
    r, g, b = np.moveaxis(pred, -1, 0)
    delta = pred - src
    tone = (delta @ np.array([.299, .587, .114])) ** 2
    color = (r - g - rg) ** 2 + (r - b - rb) ** 2
    change = (delta ** 2).mean(axis=-1)
    return {
        "hue": color * editable,
        "tone": tone * editable,
        "pupil": change * pupil,
        "glint": change * glint,
        "outside": change * ~(iris | pupil | glint),
    }

