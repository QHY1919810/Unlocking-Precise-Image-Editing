"""Geometry checks for inverse grids and star-shaped contours."""
import numpy as np

from .bands import _positive
from .flight import _mask, _real, sample_visible


def _grid(xy):
    g = _real(xy)
    if g.ndim != 3 or g.shape[-1] != 2 or min(g.shape[:2]) < 2:
        raise ValueError("Use an H x W x 2 grid with at least one complete cell")
    return g


def _edges(g):
    u = np.diff(g, axis=1)
    v = np.diff(g, axis=0)
    return u[:-1], u[1:], v[:, :-1], v[:, 1:]


def _det(u, v):
    return u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]


def _corners(g):
    top, bottom, left, right = _edges(g)
    return _real(np.stack([_det(x, y) for x in (top, bottom) for y in (left, right)]))


def cell_bounds(xy):
    """Return min and max Jacobian determinant per bilinear grid cell.

    Use (x, y) coordinates in source pixels on a unit destination lattice.
    A positive lower bound preserves local orientation inside that cell.
    """
    corners = _corners(_grid(xy))
    return corners.min(axis=0), corners.max(axis=0)


def _path_minimum(start, first, end):
    # Each corner determinant is quadratic in interpolation time.
    # Its middle Bernstein coefficient is half the two mixed determinants.
    a, b, c, d = _edges(start)
    e, f, g, h = _edges(end)
    middle = _real(np.stack([.5*_det(u, y) + .5*_det(x, v)
                             for u, x in ((a, e), (b, f))
                             for v, y in ((c, g), (d, h))]))
    last = _corners(end)
    minimum = min(first.min(), last.min())
    inside = (middle < first) & (middle < last)
    if inside.any():
        left, mid, right = first[inside], middle[inside], last[inside]
        t = _real((left-mid)/_real((left-mid)+(right-mid)))
        stationary = _real((1-t)**2*left + 2*t*(1-t)*mid + t**2*right)
        minimum = min(minimum, stationary.min())
    return minimum


def limit_grid_step(current, proposed, *, floor, fixed=None):
    """Backtrack the whole update until the continuous path clears floor.

    Preserve fixed nodes at their current coordinates. Test the full step
    then up to 32 halvings. Return (grid, fraction), with zero on exhaustion.
    The starting grid must have every corner determinant at least floor.
    """
    a, b = _grid(current), _grid(proposed)
    if a.shape != b.shape:
        raise ValueError("Grid shapes must agree")
    threshold = _positive(floor)
    first = _corners(a)
    if first.min() < threshold:
        raise ValueError("Starting grid already violates the area floor")
    target = np.where(_mask(fixed, a.shape[:2])[..., None], a, b)
    for i in range(33):
        fraction = 2.**(-i)
        trial = target if i == 0 else a + fraction*(target-a)
        if _path_minimum(a, first, trial) >= threshold:
            return trial, fraction
    return a.copy(), 0.


def visible_taps(xy, *, fixed=None, occluded=None, front=None):
    """Return surviving bilinear weight, donor centroid and usable mask.

    The source and destination have identical H x W shape. Weight is zero
    outside the active grid or at fixed destinations. At unusable cells the
    centroid falls back to the original destination coordinates.
    """
    grid = _real(xy)
    if grid.ndim != 3 or grid.shape[-1] != 2:
        raise ValueError("Use H x W x 2 sample coordinates")
    shape = grid.shape[:2]
    visible = ~_mask(occluded, shape)
    y, x = np.indices(shape, dtype=float)
    weights, active = sample_visible(visible[None].astype(float), grid, fixed=fixed, front=front)
    donors, usable = sample_visible(np.stack((x, y)), grid, fixed=fixed,
                                    occluded=occluded, front=front)
    return np.where(active, weights[0], 0.), np.moveaxis(donors, 0, -1), usable


def radial_clearance(points, center, angles, radii):
    """Return signed radial offsets from a periodic polar contour.

    Supply (..., 2) xy points, one center and strictly increasing angles
    in degrees spanning less than one turn. Linearly interpolate positive
    radii across the seam too. Positive offsets are outside. The angle at
    the center is defined as zero. This measures along rays.
    """
    p, c, theta, r = map(_real, (points, center, angles, radii))
    if p.shape[-1:] != (2,) or c.shape != (2,):
        raise ValueError("Use xy pairs")
    if (theta.ndim != 1 or len(theta) < 2 or r.shape != theta.shape or np.any(r <= 0)
            or np.any(np.diff(theta) <= 0) or theta[-1]-theta[0] >= 360):
        raise ValueError("Supply ordered angles and matching positive radii for one turn")
    x, y = np.moveaxis(_real(p-c), -1, 0)
    distance = np.hypot(x, y)
    angle = np.where(distance == 0, 0., np.degrees(np.arctan2(y, x)))
    contour = np.interp(angle, theta, r, period=360.)
    return distance - contour

