"""Orthographic cap geometry and column-wise evidence for moving boundaries."""
import numpy as np

from .bands import _positive
from .flight import _mask, _real


def cap_sections(offsets, *, radius, vertical, height, elevation):
    """Project a spheroid clipped by a horizontal plane.

    Offsets are horizontal distances from the axis. Radius and vertical
    are equatorial and polar semiaxes. Height runs from the cut to the
    apex. Elevation is in degrees above the horizontal. Return top, bottom
    and near contact arc relative to the plane center (positive down),
    plus the volume of the cap. Missing intersections are NaN.
    """
    u = _real(offsets)
    a, b, h = map(_positive, (radius, vertical, height))
    theta = _real(elevation)
    if theta.ndim or not 0 <= theta <= 90 or h > 2*b:
        raise ValueError("Use 0 to 90 degrees and height at most twice the polar radius")
    s = np.sin(np.deg2rad(theta))
    c = 0.0 if theta == 90 else np.cos(np.deg2rad(theta))
    center = h-b
    q = np.sqrt(np.maximum(0., 1-(np.minimum(abs(u), a)/a)**2))
    half = np.hypot(b*c, a*s)
    root = a*np.sqrt(h/b*(2-h/b))
    intersects = abs(u) <= root
    visible = (abs(u) <= a) if center >= 0 else intersects
    arc = s*np.sqrt(np.maximum(0., (root-abs(u))*(root+abs(u))))
    # A tangent below the cut is replaced by the corresponding rim point.
    tangent = b*(b*c/half)*q
    top = np.where(center + tangent < 0, -arc, -center*c-half*q)
    bottom = np.where(center - tangent < 0, arc, -center*c+half*q)
    volume = np.pi*a*a*h*(h/b)*(1-h/(3*b))
    return (np.where(visible, top, np.nan), np.where(visible, bottom, np.nan),
            np.where(intersects, arc, np.nan), float(volume))


def edge_offsets(tone, columns, expected, *, radius, minimum, relative=1.,
                 pick="strongest", excluded=None):
    """Measure vertical edge offsets on selected columns of a scalar grid.

    Search integer rows around each rounded expectation. Use the absolute
    two-row difference across a candidate. Return signed offsets, selected
    strengths and a detection mask. Missing offsets are NaN. Both adjacent
    cells and the center must be available. Ties favor the upper row.
    """
    a, x, target = _real(tone), np.asarray(columns), _real(expected)
    if a.ndim != 2 or x.ndim != 1 or x.shape != target.shape or x.dtype.kind not in 'iu':
        raise ValueError("Use a scalar grid and matching column and expected-row vectors")
    h, w = a.shape
    if x.min() < 0 or x.max() >= w or np.any(target < 0) or np.any(target > h-1):
        raise ValueError("Supply in-frame columns and expectations")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Use a nonnegative integer search radius")
    fraction = _real(relative)
    threshold = _positive(minimum)
    if fraction.ndim or not 0 <= fraction <= 1 or pick not in ("strongest", "first"):
        raise ValueError("Use a relative threshold in [0, 1] and strongest or first")
    keep = ~_mask(excluded, a.shape)
    x = x.astype(np.intp, copy=False)
    r = min(int(radius), h-1)
    rows = np.rint(target).astype(np.intp)[None, :] + np.arange(-r, r+1)[:, None]
    valid = (rows > 0) & (rows < h-1)
    above, below = (rows-1).clip(0, h-1), (rows+1).clip(0, h-1)
    valid &= keep[above, x] & keep[below, x] & keep[rows.clip(0, h-1), x]
    response = np.abs(np.subtract(a[below, x], a[above, x],
                                  out=np.zeros(rows.shape), where=valid))
    peak = response.max(axis=0)
    found = peak >= threshold
    if pick == "first":
        index = (response >= np.maximum(threshold, fraction*peak)).argmax(axis=0)
    else:
        index = response.argmax(axis=0)
    loc = index, np.arange(len(x))
    return (np.where(found, rows[loc]-target, np.nan),
            np.where(found, response[loc], 0.), found)
