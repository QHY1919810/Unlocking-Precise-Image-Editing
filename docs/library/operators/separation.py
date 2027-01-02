"""Measure ordered local contrasts on one registered intensity plane."""
import numpy as np

from .flight import _mask, _real


def separation_loss(tone, bright, dark, *, margins, weights, protected=None):
    """Return summed squared shortfall, derivative w.r.t. tone and signed gaps.

    Each pair of soft masks defines two local means. Exclude protected
    samples before normalization. Different pairs may share samples.
    Require disjoint sides within each pair and support for both means.
    """
    plane = _real(tone)
    if plane.ndim != 2 or np.max(np.abs(plane)) > 1:
        raise ValueError("Expected H x W tone in [-1, 1]")
    keep = ~_mask(protected, plane.shape)
    high, low = _real(bright), _real(dark)
    if high.ndim != 3 or high.shape[1:] != plane.shape or low.shape != high.shape:
        raise ValueError("Use two matching K x H x W stacks")
    targets, costs = _real(margins), _real(weights)
    if targets.shape != (len(high),) or costs.shape != targets.shape:
        raise ValueError("Supply one margin and weight per pair")
    if np.any((targets < 0) | (targets > 2)) or np.any(costs < 0):
        raise ValueError("Use margins in [0, 2] and nonnegative weights")

    def normalize(stack):
        if np.any((stack < 0) | (stack > 1)):
            raise ValueError("Use numeric masks in [0, 1]")
        clean = stack * keep
        mass = clean.sum(axis=(1, 2), keepdims=True)
        if np.any(mass == 0):
            raise ValueError("Missing support after exclusions")
        return clean / mass

    pos, neg = normalize(high), normalize(low)
    if np.any((pos > 0) & (neg > 0)):
        raise ValueError("Separate the two sides of each comparison")
    direction = pos - neg
    gaps = np.sum(direction * plane, axis=(1, 2))
    missing = np.maximum(targets - gaps, 0.)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = costs * missing
        loss = np.sum(scaled * missing)
        grad = -2 * np.sum(scaled[:, None, None] * direction, axis=0)
    if not np.isfinite(loss) or not np.isfinite(grad).all():
        raise ValueError("Rescale the comparison weights")
    return float(loss), grad, gaps
