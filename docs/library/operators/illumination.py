"""NumPy lighting cues derived from a single scene's feature maps.

Arrays use C x H x W for features, H x W for masks and (x, y) for points.
All outputs are new float64 arrays. This module has no model or image I/O.
"""
import numpy as np

from .flight import _features, _real, sample_visible


def _mask(a, shape):
    v = np.asarray(a)
    v = v.astype(float) if v.dtype.kind == "b" else _real(v)
    if v.shape != shape or not v.size or np.any((v < 0) | (v > 1)):
        raise ValueError("Expected spatial weights in [0, 1] matching the grid")
    return v


def aperture_spill(opening, receiver, light, distances, weights):
    """Estimate directional spill onto a surface near an opening.

    Probe the opening toward the projected light in grid units. Off-grid
    probes and probes beyond the light contribute zero. The original sum
    of weights stays fixed so losing probes cannot amplify a remaining tap.
    """
    shape = np.shape(opening)
    if len(shape) != 2:
        raise ValueError("Expected a two-dimensional opening")
    pane = _mask(opening, shape)
    surface = _mask(receiver, shape)
    source, spans, taps = map(_real, (light, distances, weights))
    if source.shape != (2,) or spans.ndim != 1 or spans.shape != taps.shape:
        raise ValueError("Use a light point and equal-length vectors of distances and weights")
    if np.any(spans <= 0) or np.any(taps < 0) or not taps.any():
        raise ValueError("Use positive distances and nonnegative weights with a positive sum")
    taps = taps / taps.max()
    y, x = np.indices(shape, dtype=float)
    dx, dy = source[0]-x, source[1]-y
    length = np.hypot(dx, dy)
    total = np.zeros(shape)
    for span, weight in zip(spans, taps / taps.sum()):
        valid = length >= span
        t = np.divide(span, length, out=np.zeros_like(length), where=valid)
        grid = np.stack((x + t*dx, y + t*dy), axis=-1)
        samples, support = sample_visible(pane[None], grid, front=valid)
        total += weight * np.where(support, samples[0], 0)
    return np.clip(total, 0, 1) * (1-pane) * surface


def _unit(vector, channels):
    v = _real(vector)
    if v.shape != (channels,) or not v.any():
        raise ValueError("Expected one nonzero direction with a value per channel")
    v = v / np.max(np.abs(v))
    return v / np.linalg.norm(v)


def reference_direction(features, positive, negative, *, exclude=None, min_norm):
    """Unit direction between weighted feature means, optionally removing one axis.

    Set min_norm in the units of the feature differences. Weak contrast
    after exclusion is rejected to avoid turning a tiny residual into a cue.
    """
    a = _features(features)
    if _real(min_norm).ndim or min_norm <= 0:
        raise ValueError("Set a positive contrast threshold")

    def average(mask):
        w = _mask(mask, a.shape[1:])
        if not w.any():
            raise ValueError("Both reference regions need positive support")
        return np.sum(a * (w / w.sum()), axis=(1, 2))

    v = average(positive) - average(negative)
    if exclude is not None:
        u = _unit(exclude, a.shape[0])
        v -= (v @ u) * u
    if not np.isfinite(v).all() or np.linalg.norm(v) <= min_norm:
        raise ValueError("Choose reference regions with stronger contrast")
    return _unit(v, a.shape[0])


def highlight_residual(features, direction, region, *, radii, limit):
    """Select positive local contrast along one material or lighting direction.

    radii is (vertical, horizontal). A zero vertical radius compares only
    along rows. Windows shrink at the boundary. region limits the output,
    while the local average uses all available neighboring feature values.
    """
    a = _features(features)
    axis = _unit(direction, a.shape[0])
    h, w = a.shape[1:]
    mask = _mask(region, (h, w))
    r = np.asarray(radii)
    if r.shape != (2,) or r.dtype.kind not in "iu" or np.any(r < 0) or not r.any():
        raise ValueError("Supply two nonnegative integer radii, at least one positive")
    if _real(limit).ndim or limit <= 0:
        raise ValueError("Use a positive scalar contrast limit")
    ry, rx = min(int(r[0]), h-1), min(int(r[1]), w-1)
    plane = np.einsum("chw,c->hw", a, axis)
    integral = np.pad(plane.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    y, x = np.ogrid[:h, :w]
    top, bottom = np.maximum(y-ry, 0), np.minimum(y+ry+1, h)
    left, right = np.maximum(x-rx, 0), np.minimum(x+rx+1, w)
    sums = (integral[bottom, right] - integral[top, right]
            - integral[bottom, left] + integral[top, left])
    contrast = plane - sums/((bottom-top)*(right-left))
    return axis[:, None, None] * (mask * np.clip(contrast, 0, limit))
