"""Cosine comparisons and ordered reprojection within one current scene."""
import numpy as np

from .bands import _region
from .flight import _features, _mask, _real, sample_visible


def _count(value, maximum):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or not 1 <= value <= maximum):
        raise ValueError("Use a positive integer no larger than the axis")
    return int(value)


def _basis(length, count):
    freq = np.arange(count)[:, None]
    phase = (np.arange(length)+.5)*(np.pi/length)
    bank = np.cos(freq*phase)*np.sqrt(2./length)
    bank[0] /= np.sqrt(2.)
    return bank


def cosine_loss(reference, observed, *, modes, flip=(False, False)):
    """Compare low cosine modes and return loss and observed-array gradient.

    Inputs are C x H x W crops with matching channel counts. They may have
    different spatial sizes. Modes and reference flips use (vertical,
    horizontal) order. At equal sizes, retaining every mode gives the
    mean squared error against the requested orientation.
    """
    a, b = _features(reference), _features(observed)
    if len(a) != len(b):
        raise ValueError("Use matching channels")
    if not isinstance(modes, (tuple, list)) or len(modes) != 2:
        raise ValueError("Specify two mode counts")
    ky = _count(modes[0], min(a.shape[1], b.shape[1]))
    kx = _count(modes[1], min(a.shape[2], b.shape[2]))
    flags = np.asarray(flip)
    if flags.shape != (2,) or flags.dtype.kind != "b":
        raise ValueError("Use two boolean flip flags")

    def project(x):
        h, w = x.shape[1:]
        left = _basis(h, ky)/np.sqrt(h)
        right = _basis(w, kx)/np.sqrt(w)
        return left @ x @ right.T, left, right

    target, _, _ = project(a)
    if flags[0]:
        target[:, 1::2, :] *= -1
    if flags[1]:
        target[:, :, 1::2] *= -1
    actual, left, right = project(b)
    error = actual-target
    grad = (2./len(b))*(left.T @ error @ right)
    return float(np.sum(error**2)/len(b)), grad


def strip_spectrum(features, centers, *, samples, modes, spacing=1.):
    """Compare curved strips by sampling each row on its own horizontal axis.

    centers are zero-based x coordinates, one per row. spacing is positive
    and scalar or per row. Use in-bounds samples only. Return C x H x modes
    coefficients normalized so the first mode is the sampled row mean.
    """
    x = _features(features)
    _, h, w = x.shape
    n = _count(samples, w)
    k = _count(modes, n)
    center, step = _real(centers), _real(spacing)
    if center.shape != (h,) or step.shape not in ((), (h,)) or np.any(step <= 0):
        raise ValueError("Supply one center per row and positive spacing")
    offsets = np.arange(n)-(n-1)/2.
    coords = center[:, None]+step.reshape(-1, 1)*offsets
    if coords.min() < 0 or coords.max() > w-1:
        raise ValueError("Strip falls outside the input")
    # Evaluate the full cosine series before projecting onto the strip.
    coeff = x @ _basis(w, w).T
    basis = _basis(n, k)/np.sqrt(n)
    freq = np.arange(w)*(np.pi/w)
    out = np.empty((len(x), h, k))
    for row in range(h):
        at = np.cos((coords[row, :, None]+.5)*freq)*np.sqrt(2./w)
        at[:, 0] /= np.sqrt(2.)
        out[:, row] = (coeff[:, row] @ at.T) @ basis.T
    return out


def reproject_layers(features, layers, *, fixed=None, occluded=None, outside="skip"):
    """Blend inverse sampling grids in order, always reading the same input.

    Supply (xy, opacity) pairs from back to front. Grids are H x W x 2 in
    source pixel-center units. Opacity is H x W in [0, 1]. Boolean fixed
    and occluded masks protect destinations and exclude sources respectively.
    Return the composed array and effective coverage at each destination.
    """
    a = _features(features)
    shape = a.shape[1:]
    locked = _mask(fixed, shape)
    hidden = _mask(occluded, shape)
    if outside not in ("skip", "reflect"):
        raise ValueError("Use skip or reflect for off-grid locations")
    result = a.copy()
    coverage = np.zeros(shape)
    size = np.array(shape[::-1], dtype=float)
    for xy, opacity in layers:
        grid = _real(xy)
        if grid.shape != (*shape, 2):
            raise ValueError("Use H x W x 2 coordinates")
        if outside == "reflect":
            # Mirror at the outer cell edges, then clamp to sample centers.
            phase = np.remainder(grid+.5, 2*size)
            grid = np.clip(size-np.abs(size-phase)-.5, 0, size-1)
        sample, ok = sample_visible(a, grid, fixed=locked, occluded=hidden)
        alpha = _region(opacity, shape)*ok
        result = (1-alpha)*result+alpha*sample
        coverage += (1-coverage)*alpha
    return result, coverage

