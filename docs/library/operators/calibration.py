"""Local material weights and region losses for aligned C x H x W features."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _real


def _inputs(reference, observed, region):
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use matching C x H x W features")
    return a, b, _region(region, a.shape[1:])


def material_gate(reference, observed, region, *, center, scale):
    """Return spatial weights for a material present in both aligned inputs.

    Center has one value per channel. Scale is a positive RMS distance.
    Multiply the two Gaussian affinities by the supplied spatial weights.
    """
    a, b, m = _inputs(reference, observed, region)
    c, s = _real(center), _positive(scale)
    if c.shape != (len(a),):
        raise ValueError("Use one center value per channel")

    def affinity(z):
        with np.errstate(over="ignore", under="ignore"):
            distance = (z-c[:, None, None])/s
            return np.exp(-.5*np.mean(distance**2, axis=0))

    return m*affinity(a)*affinity(b)


def edge_loss(reference, observed, region, *, order):
    """Return signed first-difference matching cost and observed gradient.

    Order maps each observed channel to one reference channel. Use every
    channel once. An edge receives the smaller of its two endpoint weights.
    Average over channels and supported edges within each axis, then sum
    the available axes. Omit edges crossing a zero-weight cell.
    """
    a, b, m = _inputs(reference, observed, region)
    idx = np.asarray(order)
    if (idx.shape != (len(a),) or idx.dtype.kind not in "iu"
            or not np.array_equal(np.sort(idx), np.arange(len(a)))):
        raise ValueError("Use a permutation of the reference channels")
    residual = np.subtract(b, a[idx], out=np.zeros_like(b), where=m > 0)
    grad = np.zeros_like(b)
    total = 0.
    used = False
    for axis in (0, 1):
        weights = np.moveaxis(m, axis, -1)
        w = np.minimum(weights[..., :-1], weights[..., 1:])
        if not w.any():
            continue
        used = True
        w = w/w.sum()/len(a)
        delta = np.diff(np.moveaxis(residual, axis+1, -1), axis=-1)
        delta[..., w == 0] = 0.
        total += np.sum(w*delta**2)
        g = np.moveaxis(grad, axis+1, -1)
        g[..., 1:] += 2*w*delta
        g[..., :-1] -= 2*w*delta
    if not used:
        raise ValueError("No adjacent supported cells")
    return float(total), grad


def grouped_tone_loss(observed, labels, targets, weights, *, absolute, bias):
    """Match several flat colors. Return loss and gradient w.r.t. observed.

    Assign H x W integer labels 0 through K-1, with -1 for excluded cells.
    Provide K x C target tones and K positive group weights. Each group
    contributes its weighted channel sum of mean squared error, mean absolute
    error times absolute and squared mean error times bias. Use zero as the
    absolute value subgradient at a match.
    """
    b = _features(observed)
    ids = np.asarray(labels)
    colors, w = _real(targets), _real(weights)
    if colors.ndim != 2 or colors.shape[1] != len(b):
        raise ValueError("Use one row per group and one column per channel")
    k = len(colors)
    if w.shape != (k,) or w.min() <= 0:
        raise ValueError("Supply a positive weight for every target")
    if (ids.dtype.kind not in "iu" or ids.shape != b.shape[1:]
            or ids.min() < -1 or ids.max() >= k):
        raise ValueError("Check label shape, type and range")
    alpha, beta = _real(absolute), _real(bias)
    if alpha.ndim or beta.ndim or min(alpha, beta) < 0:
        raise ValueError("Use nonnegative scalar coefficients")
    active = ids != -1
    groups = ids[active].astype(np.intp)
    count = np.bincount(groups, minlength=k)
    if not count.all():
        raise ValueError("Every target needs at least one cell")
    diff = b[:, active].T - colors[groups]
    mean = np.zeros_like(colors)
    np.add.at(mean, groups, diff)
    mean /= count[:, None]
    share = (w/count)[groups, None]
    cost = np.sum(share*(diff**2 + alpha*np.abs(diff))) + beta*np.sum(w[:, None]*mean**2)
    grad = np.zeros_like(b)
    grad[:, active] = (share*(2*diff + alpha*np.sign(diff) + 2*beta*mean[groups])).T
    return float(cost), grad

