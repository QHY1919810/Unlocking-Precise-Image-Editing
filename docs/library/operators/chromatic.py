"""Color coordinates and tone controls for aligned channel-first features."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _mean, _real


def _directions(rows, channels):
    a = _real(rows)
    if a.ndim != 2 or a.shape[1] != channels or len(a) > channels:
        raise ValueError("Supply at most C row vectors of length C")
    scale = np.max(np.abs(a), axis=1, keepdims=True)
    if not scale.all():
        raise ValueError("A direction cannot be zero")
    unit = a/scale
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    if np.linalg.svd(unit, compute_uv=False)[-1] < 1e-8:
        raise ValueError("Choose independent directions")
    return unit


def palette_coordinate(features, background, foreground, *, min_distance):
    """Project C x H x W values onto a two-color line.

    Return the unbounded coordinate, a smooth weight in [0, 1], and the
    Euclidean distance to the infinite line at each site.
    """
    x = _features(features)
    a, b = _real(background), _real(foreground)
    if a.shape != (len(x),) or b.shape != a.shape:
        raise ValueError("Supply one value per channel for each endpoint")
    axis = _real(b-a)
    length = np.hypot.reduce(axis)
    if not np.isfinite(length) or length < _positive(min_distance):
        raise ValueError("Insufficient separation of color endpoints")
    unit = axis/length
    delta = x-a[:, None, None]
    along = np.einsum("chw,c->hw", delta, unit)
    distance = np.hypot.reduce(delta-unit[:, None, None]*along, axis=0)
    position = along/length
    t = np.clip(position, 0, 1)
    return position, t*t*(3-2*t), distance


def fit_color_response(colors, features, region, *, ridge, min_spread):
    """Fit a centered linear map from color changes to feature changes.

    Return a features-by-colors matrix and descending singular values of
    centered color samples weighted by the square root of normalized mass.
    Reject fits with insufficient variation in any color direction.
    """
    x, y = _features(colors), _features(features)
    if x.shape[1:] != y.shape[1:]:
        raise ValueError("Use aligned spatial grids")
    m = _region(region, x.shape[1:])
    penalty, floor = _positive(ridge), _positive(min_spread)
    active = m > 0
    if active.sum() <= len(x):
        raise ValueError("Too few supported samples for centered regression")
    weight = m[active]/m[active].sum()

    def centered(data):
        values = data[:, active].T
        shift = values-values[0]
        return (shift-weight@shift)*np.sqrt(weight[:, None])

    u, s, vh = np.linalg.svd(centered(x), full_matrices=False)
    if s[-1] < floor or s[-1] <= s[0]*np.finfo(float).eps*max(u.shape):
        raise ValueError("Color variation is too small or rank deficient")
    response = (vh.T*(s/(s*s+penalty))) @ (u.T@centered(y))
    return response.T, s


def tint_projection(change, region, light, tints, *, radius, min_density):
    """Extract a local tint component perpendicular to a brightness axis.

    Tints are rows. Average over a clipped square using spatial weights.
    Divide by at least min_density to attenuate sparse support. Return the
    weighted component and the fraction of local support before flooring.
    """
    x = _features(change)
    m = _region(region, x.shape[1:])
    axis, rows = _real(light), _real(tints)
    if axis.shape != (len(x),) or rows.ndim != 2 or rows.shape[1] != len(x):
        raise ValueError("Supply a C-vector and K x C tint directions")
    vectors = _directions(np.vstack((axis, rows)), len(x))
    basis = np.linalg.qr(vectors.T, mode="reduced")[0][:, 1:]
    floor = _positive(min_density)
    if floor > 1 or isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Use a nonnegative integer radius and density in (0, 1]")
    r = min(int(radius), max(m.shape))
    density = np.clip(_mean(m[None], r)[0], 0., 1.) if r else m.copy()
    local = _mean(x*m, r) if r else x*m
    local /= np.maximum(density, floor)
    projected = basis@(basis.T@local.reshape(len(x), -1))
    return m*projected.reshape(x.shape), density


def accent_loss(reference, observed, shift, region, *, axes, weights):
    """Request a signed change on the first axis and preserve the others.

    Axes are independent rows with caller-defined scales. Use a signed
    H x W shift in the first row's units and a positive weight per row.
    Return the sum of weighted axis MSEs and the observation gradient.
    """
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use aligned feature arrays of equal shape")
    m = _region(region, a.shape[1:])
    matrix, target, w = map(_real, (axes, shift, weights))
    _directions(matrix, len(a))
    if target.shape != m.shape or not m.any():
        raise ValueError("Use an H x W shift and nonempty region")
    if w.shape != (len(matrix),) or w.min() <= 0:
        raise ValueError("Use positive weights for each direction")
    delta = np.subtract(b, a, out=np.zeros_like(a), where=m > 0)
    residual = np.einsum("kc,chw->khw", matrix, delta)
    residual[0] -= np.where(m > 0, target, 0.)
    weighted = residual*w[:, None, None]*(m/m.sum())
    return float(np.sum(weighted*residual)), 2*np.einsum("kc,khw->chw", matrix, weighted)

