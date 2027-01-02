"""Local feature contrast within weighted regions of one scene."""
import numpy as np

from .flight import _features, _mean, _real


def _positive(value):
    a = _real(value)
    if a.ndim or a <= 0:
        raise ValueError("Expected a positive scalar")
    return float(a)


def _region(value, shape):
    m = _real(value)
    if m.shape != shape or m.min() < 0 or m.max() > 1:
        raise ValueError("Use numeric H x W weights in [0, 1]")
    return m


def _average(mask, radius):
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 1:
        raise ValueError("Use a positive integer radius")
    radius = min(int(radius), max(mask.shape))
    density = _mean(mask[None], radius)
    if np.any((mask > 0) & (density < 1e-10)):
        raise ValueError("Insufficient local support. Trim negligible weights")

    def average(x):
        total = _mean(x*mask, radius)
        return np.divide(total, density, out=np.zeros_like(total), where=mask[None] > 0)

    return average


def peer_contrast(estimate, region, peers, *, radius, floor, max_boost, limit):
    """Boost existing detail when its power falls below the mean of peer powers.

    peers is K x H x W. Each peer contributes one vote regardless of area.
    Return an additive C x H x W correction and the fractional boost before
    component clipping and region weighting. An empty target gives zero.
    """
    x = _features(estimate)
    mask = _region(region, x.shape[1:])
    others = _features(peers)
    floor, cap, limit = map(_positive, (floor, max_boost, limit))
    if others.shape[1:] != mask.shape or others.min() < 0 or others.max() > 1:
        raise ValueError("Use K x H x W peer weights in [0, 1]")
    if np.any(others.sum(axis=(1, 2)) == 0):
        raise ValueError("Every peer needs positive support")

    def band(m):
        detail = np.where(m > 0, x - _average(m, radius)(x), 0)
        power = np.sum(m*np.mean(detail**2, axis=0))/m.sum()
        return detail, power

    if not mask.any():
        _average(mask, radius)
        return np.zeros_like(x), 0.0
    target = np.mean([band(m)[1] for m in others])
    detail, power = band(mask)
    boost = float(np.clip(np.sqrt(target/(power+floor))-1, 0, cap))
    return mask*np.clip(boost*detail, -limit, limit), boost


def stroke_correction(reference, estimate, region, *, radius, floor, gain_bounds, limit):
    """Restore aligned detail while suppressing local drift in the correction.

    The region controls all local statistics as well as output coverage.
    Gain is the current-to-reference local RMS ratio with a variance floor.
    Clip after subtracting the local mean of the residual.
    """
    a, b = _features(reference), _features(estimate)
    if a.shape != b.shape:
        raise ValueError("Use aligned feature maps")
    mask = _region(region, a.shape[1:])
    floor, limit = map(_positive, (floor, limit))
    bounds = _real(gain_bounds)
    if bounds.shape != (2,) or not 0 <= bounds[0] <= 1 <= bounds[1]:
        raise ValueError("Use two nonnegative gains bracketing one")
    average = _average(mask, radius)

    def split(x):
        detail = np.where(mask > 0, x - average(x), 0)
        power = average(np.mean(detail**2, axis=0, keepdims=True))
        return detail, np.sqrt(np.maximum(power, 0)+floor)

    guide, base = split(a)
    current, rms = split(b)
    gain = np.clip(rms/base, *bounds)
    error = gain*guide-current
    return mask*np.clip(error-average(error), -limit, limit)

