"""Inspect overlap and disagreement between aligned guidance fields."""
import numpy as np

from .bands import _positive, _region
from .flight import _features
from .structure import _sum9


def _fields(a, b, region):
    x, y = _features(a), _features(b)
    if x.shape != y.shape:
        raise ValueError("Use matching feature fields")
    weight = _region(region, x.shape[1:])
    mass = _sum9(weight[None])[0]
    active = weight > 0

    def mean(values):
        total = _sum9((weight * values)[None])[0]
        return np.divide(total, mass, out=np.zeros_like(total), where=active)

    return np.where(active, x, 0.), np.where(active, y, 0.), weight, mean


def drift_trust(previous, current, region, *, scale):
    """Measure agreement of comparable predictions on a common feature grid.

    Return 1 / (1 + scale * local MSE) on eligible sites, zero elsewhere.
    Average over channels and then over a clipped, weighted 3 x 3 window.
    """
    a, b, weight, mean = _fields(previous, current, region)
    drift = mean(np.square(b - a).mean(axis=0))
    return np.where(weight > 0, 1 / (1 + _positive(scale) * drift), 0.)


def shared_detail(detail, guide, region, *, ridge, limit):
    """Estimate a bounded nonnegative multiple of an aligned guide.

    Fit one coefficient across channels and a weighted 3 x 3 window per
    site. Return the region-weighted component and the unweighted local
    coefficient. Excluded sites contribute to neither fit nor output.
    """
    a, b, weight, mean = _fields(detail, guide, region)
    energy = mean(np.square(b).sum(axis=0))
    overlap = mean((a * b).sum(axis=0))
    coefficient = np.clip(overlap / (energy + _positive(ridge)), 0., _positive(limit))
    return b * (weight * coefficient), coefficient
