"""Observe channel shortfalls and bound the brightness of aligned RGB targets."""
import numpy as np

from .bands import _region
from .flight import _features, _real


def _unit(value):
    x = _real(value)
    if x.ndim or not 0 <= x <= 1:
        raise ValueError("Use a scalar in [0, 1]")
    return float(x)


def _inputs(rgb, region):
    a = _features(rgb)
    if len(a) != 3 or a.min() < 0 or a.max() > 1:
        raise ValueError("Use a normalized 3 x H x W RGB array")
    return a, _region(region, a.shape[1:])


def channel_deficit_loss(rgb, region, *, channel, margin, quadratic):
    """Penalize a selected channel falling below both other channels.

    Return a weighted mean loss, its observation gradient and the signed
    deficit before applying the margin. Excluded cells return zero.
    Split ties equally between the two comparison channels. At the
    hinge use zero derivative.
    """
    a, weight = _inputs(rgb, region)
    if (isinstance(channel, bool) or not isinstance(channel, (int, np.integer))
            or channel not in (0, 1, 2)):
        raise ValueError("Select channel 0, 1 or 2")
    q = _real(quadratic)
    if q.ndim or q < 0 or not weight.any():
        raise ValueError("Use a nonnegative quadratic factor and nonempty region")
    i, j = [k for k in range(3) if k != channel]
    deficit = np.minimum(a[i], a[j]) - a[channel]
    excess = np.maximum(deficit - _unit(margin), 0.)
    mass = weight / weight.max()
    mass /= mass.sum()
    loss = np.sum(mass * excess * (1 + q*excess))
    slope = np.where(excess > 0, mass * (1 + 2*q*excess), 0.)
    gradient = np.zeros_like(a)
    gradient[channel] = -slope
    gradient[i] = slope * np.where(a[i] == a[j], .5, a[i] < a[j])
    gradient[j] = slope - gradient[i]
    return float(loss), gradient, np.where(weight > 0, deficit, 0.)


def highlight_target(rgb, region, *, floor, strength, protected=None):
    """Reduce mean RGB above a floor while retaining channel ratios.

    Region and optional protection are soft weights in [0, 1]. Return
    the adjusted observation target and the drop in arithmetic mean RGB.
    """
    a, weight = _inputs(rgb, region)
    if protected is not None:
        weight = weight * (1 - _region(protected, weight.shape))
    tone = a.mean(axis=0)
    drop = _unit(strength) * weight * np.maximum(tone - _unit(floor), 0.)
    fraction = np.divide(drop, tone, out=np.zeros_like(tone), where=tone > 0)
    return a * (1 - fraction), drop
