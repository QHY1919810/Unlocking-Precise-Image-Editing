"""Geometry and discrete registration for features of a single scene."""
import numpy as np

from .flight import _features, _real


def _pair(values, minimum):
    a = np.asarray(values)
    if (a.shape != (2,) or a.dtype.kind not in "iu" or np.any(a < minimum)
            or any(isinstance(x, (bool, np.bool_)) for x in values)):
        raise ValueError("Expected two integers in range")
    return tuple(map(int, a))


def quad_grid(corners, shape):
    """Map a rectangular grid onto a convex quadrilateral by homography.

    Give source pixel centers in (x, y) order corresponding to the output's
    top left, top right, bottom right and bottom left centers. Return an
    H x W x 2 array for inverse sampling. Each output dimension must be >= 2.
    """
    points = _real(corners)
    if points.shape != (4, 2):
        raise ValueError("Provide four 2D corners")
    height, width = _pair(shape, 2)
    origin = points.mean(axis=0)
    scale = np.max(np.abs(points-origin))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Degenerate quad")
    p = (points-origin)/scale
    edges = np.roll(p, -1, axis=0)-p
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0]*following[:, 1]-edges[:, 1]*following[:, 0]
    if not ((turns > 1e-10).all() or (turns < -1e-10).all()):
        raise ValueError("Use a convex, cyclically ordered quad with distinct corners")

    unit = np.array([[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
    system = np.zeros((8, 8))
    system[::2, :3] = system[1::2, 3:6] = unit
    system[:, 6:] = -np.repeat(unit[:, :2], 2, axis=0)*p.reshape(-1, 1)
    try:
        h = np.append(np.linalg.solve(system, p.ravel()), 1.).reshape(3, 3)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular projective fit") from exc
    if not np.isfinite(h).all() or (unit @ h[2]).min() <= 1e-10:
        raise ValueError("Unstable perspective")
    y, x = np.ogrid[:height, :width]
    projected = h[:, 0]*(x[..., None]/(width-1)) + h[:, 1]*(y[..., None]/(height-1)) + h[:, 2]
    return origin+scale*projected[..., :2]/projected[..., 2:]


def _swaps(length, count):
    if length % count:
        raise ValueError("Bands must partition their axis exactly")
    base = np.arange(length).reshape(count, -1)
    yield base.ravel()
    for i in range(count):
        for j in range(i+1, count):
            perm = base.copy()
            perm[[i, j]] = base[[j, i]]
            yield perm.ravel()


def fit_band_swaps(reference, observed, bands):
    """Find at most one row-band and one column-band exchange by joint MSE.

    Return row indices, column indices, best MSE and second-best MSE.
    A tie (including repeated motifs) gives no evidence for a unique mapping.
    The identity comes first on each axis. Use small band counts.
    """
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use two matching C x H x W panels")
    nr, nc = _pair(bands, 1)
    if (nr, nc) == (1, 1):
        raise ValueError("At least one axis must have multiple bands")
    columns = list(_swaps(a.shape[2], nc))
    best = second = np.inf
    for rows in _swaps(a.shape[1], nr):
        candidate = a[:, rows, :]
        for cols in columns:
            score = float(np.mean((candidate[:, :, cols]-b)**2))
            if not np.isfinite(score):
                raise ValueError("Rescale features before fitting")
            if score < best:
                winner = rows, cols
                second, best = best, score
            elif score < second:
                second = score
    return *winner, best, second


def mark_window(tone, *, threshold, padding=(0, 0)):
    """Bound high-contrast marks in a normalized scalar patch.

    Return (row slice, column slice) relative to the patch, or None if
    nothing exceeds the threshold. Padding is (vertical, horizontal).
    """
    a = _real(tone)
    level = _real(threshold)
    if a.ndim != 2 or a.min() < 0 or a.max() > 1:
        raise ValueError("Supply a normalized H x W tone field")
    if level.ndim or not 0 < level <= 1:
        raise ValueError("Use a threshold in (0, 1]")
    dy, dx = _pair(padding, 0)
    background = np.median(a)
    y, x = np.where(abs(a-background) > level*max(background, 1-background))
    if not y.size:
        return None
    return (slice(max(0, int(y.min())-dy), min(a.shape[0], int(y.max())+1+dy)),
            slice(max(0, int(x.min())-dx), min(a.shape[1], int(x.max())+1+dx)))

