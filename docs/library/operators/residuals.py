"""Bounded controls for residual feature maps within a single scene."""
import numpy as np

from .bands import _average, _positive, _region
from .flight import _features


def _center(a, m):
    if not m.any():
        raise ValueError("Choose a nonempty sample")
    return np.sum(a*(m/m.sum()), axis=(1, 2), keepdims=True)


def balanced_contour(change, region, contour, *, limit):
    """Return a correction that preserves each channel sum over the region.

    The whole region participates in compensation. Use zero region weights
    wherever a correction would be unsafe, including inside the contour.
    """
    x = _features(change)
    m = _region(region, x.shape[1:])
    edge = _region(contour, x.shape[1:])
    cap = _positive(limit)
    if not m.any():
        return np.zeros_like(x)
    bias = edge*np.clip(x-_center(x, m), -cap, cap)
    balanced = bias-_center(bias, m)
    # The second centering can exceed the cap. A shared scale preserves balance.
    scale = cap/max(cap, np.max(np.abs(balanced[:, m > 0])))
    return -m*balanced*scale


def sampled_drift(change, region, sample, *, max_fraction, min_norm):
    """Cancel positive projections onto a drift vector measured in a sample.

    max_fraction bounds the magnitude in multiples of the sample mean norm.
    Return zero when the sample mean is weaker than or equal to min_norm.
    """
    x = _features(change)
    m = _region(region, x.shape[1:])
    patch = _region(sample, x.shape[1:])
    fraction, threshold = _positive(max_fraction), _positive(min_norm)
    drift = _center(x, patch)
    length = np.linalg.norm(drift)
    if length <= threshold:
        return np.zeros_like(x)
    axis = drift/length
    along = np.sum(x*axis, axis=0)
    return -axis*m*np.clip(along, 0, fraction*length)


def novel_detail(reference, estimate, region, *, radius, min_norm, limit):
    """Return the part of detail change orthogonal to the reference detail.

    The result is a component to inspect, attenuate or reinforce. Ignore
    weak reference detail and cap each spatial vector by its Euclidean norm.
    """
    a, b = _features(reference), _features(estimate)
    if a.shape != b.shape:
        raise ValueError("Use aligned feature maps")
    m = _region(region, a.shape[1:])
    threshold, cap = _positive(min_norm), _positive(limit)
    mean = _average(m, radius)
    guide = np.where(m > 0, a-mean(a), 0)
    change = np.subtract(b, a, out=np.zeros_like(a), where=m > 0)
    fine = change-mean(change)
    length = np.linalg.norm(guide, axis=0)
    valid = (m > 0) & (length > threshold)
    axis = np.divide(guide, length, out=np.zeros_like(guide), where=valid)
    residual = fine-axis*np.sum(axis*fine, axis=0)
    scale = cap/np.maximum(cap, np.linalg.norm(residual, axis=0))
    return residual*(valid*m*scale)

