"""Single-scene feature transport behind stationary markings.

Features are C x H x W, masks are H x W, and the inverse sampling grid is
H x W x 2 in (x, y) order. The operators have no model or file dependencies.
"""
import numpy as np

from .flight import _features, _real, sample_visible


def _coverage(values, shape):
    a = np.asarray(values)
    a = a.astype(float) if a.dtype.kind == "b" else _real(a)
    if a.shape != shape or np.any((a < 0) | (a > 1)):
        raise ValueError("Use spatial weights in [0, 1] matching the feature grid")
    return a


def fit_transition(features, fraction, reference, *, min_spread):
    """Estimate a background blending two constant feature vectors.

    fraction gives the second component's share at each site. reference
    weights the visible samples used to fit the two endpoints. Set zero
    weight on marks, padding and unrelated surfaces. min_spread is a lower
    bound on the weighted standard deviation of the sampled fractions.
    """
    a = _features(features)
    t = _coverage(fraction, a.shape[1:])
    w = _coverage(reference, a.shape[1:])
    if _real(min_spread).ndim or not 0 < min_spread <= .5:
        raise ValueError("Select a positive minimum spread up to 0.5")
    if not w.any():
        raise ValueError("No visible reference samples")
    w = w / w.sum()
    d = t - np.sum(w*t)
    variance = np.sum(w*d*d)
    if variance == 0 or np.sqrt(variance) < min_spread:
        raise ValueError("Reference samples do not span enough of the transition")
    mean = np.sum(a*w, axis=(1, 2), keepdims=True)
    slope = np.sum((a-mean)*(w*d), axis=(1, 2), keepdims=True) / variance
    return mean + slope*d


def move_behind_marks(features, xy, background, opacity, *, region, known=None, front=None):
    """Move an underlying field while keeping an overlay in its original frame.

    background supplies the unmarked field wherever opacity is positive.
    A false known entry flags an unreliable background estimate there.
    region controls the destination update. front is a boolean projection
    validity mask. Return a new feature map and the supported update sites.
    """
    a, field = _features(features), _features(background)
    if field.shape != a.shape:
        raise ValueError("Background and features must share the same shape")
    shape = a.shape[1:]
    alpha = _coverage(opacity, shape)
    strength = _coverage(region, shape) * (1-alpha)
    covered = alpha > 0
    missing = np.zeros(shape, dtype=bool)
    if known is not None:
        known = np.asarray(known)
        if known.shape != shape or known.dtype.kind != "b":
            raise ValueError("Expected boolean background validity on the source grid")
        missing = covered & ~known
    clean = np.where(covered, field, a)
    # Transport a validity channel too. Reject a footprint touching an
    # unknown mark instead of partially filling it from other neighbors.
    stack = np.concatenate((clean, missing[None]))
    moved, valid = sample_visible(stack, xy, fixed=(strength == 0) | missing, front=front)
    supported = valid & (moved[-1] == 0)
    out = a.copy()
    out[:, supported] += strength[supported] * (
        moved[:-1, supported] - clean[:, supported])
    return out, supported
