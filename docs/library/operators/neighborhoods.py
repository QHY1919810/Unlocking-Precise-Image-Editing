"""Window planning, checked feature refresh and two-axis detail diagnostics."""
import numpy as np

from .bands import _positive
from .flight import _mask, _real


def local_window(changed, *, radius, alignment=(1, 1)):
    """Plan a crop for a shape-preserving operator with finite spatial support.

    Return (row slice, column slice), affected cells and check cells.
    Both masks use crop coordinates. An empty change set gives empty slices.
    Radius is the total dependency radius, in grid cells. Alignment gives
    positive row and column multiples, clipped at the real boundary.
    """
    m = np.asarray(changed)
    if m.ndim != 2 or not m.size or m.dtype.kind != 'b':
        raise ValueError("Use a nonempty boolean change map")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Supply a nonnegative integer dependency radius")
    if np.shape(alignment) != (2,) or any(
            isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            or k < 1 for k in alignment):
        raise ValueError("Supply positive integer alignment multiples")
    r = int(radius)
    if not m.any():
        empty = (slice(0, 0), slice(0, 0))
        return empty, m[empty].copy(), m[empty].copy()

    # Include all affected outputs, a check ring and its own input context.
    slices = []
    for axis, size in enumerate(m.shape):
        k = int(alignment[axis])
        indices = np.flatnonzero(m.any(axis=1-axis))
        start = max(0, int(indices[0]) - 2*r - 1)
        end = min(size, int(indices[-1]) + 2*r + 2)
        slices.append(slice(start//k*k, min(size, ((end+k-1)//k)*k)))
    crop = tuple(slices)
    dirty = m[crop].copy()
    safe = np.ones_like(dirty)
    for axis, span in enumerate(crop):
        n = dirty.shape[axis]
        pos = np.arange(n).reshape((-1, 1) if axis == 0 else (1, -1))
        if span.start:
            safe &= pos >= r
        if span.stop < m.shape[axis]:
            safe &= pos < n-r
        # Prefix sums give a clipped square dilation without edge wrap.
        idx = np.arange(n)
        width = min(r, n)
        pads = [(0, 0), (0, 0)]
        pads[axis] = (1, 0)
        sums = np.pad(dirty.cumsum(axis=axis), pads)
        hi = sums.take(np.minimum(n, idx+width+1), axis=axis)
        lo = sums.take(np.maximum(0, idx-width), axis=axis)
        dirty = hi > lo
    return crop, dirty, safe & ~dirty


def checked_refresh(previous, local, changed, *, radius, alignment=(1, 1)):
    """Copy affected outputs only if every safe, unchanged cell agrees.

    Inputs are full and cropped floating-point C x H x W outputs in the
    same dtype. Return None for full recomputation on mismatch or missing
    evidence. An empty change set uses a copy of previous and requires
    local=None. The caller must establish locality and parent identity.
    """
    old = np.asarray(previous)
    if old.ndim != 3 or not old.size or old.dtype.kind != 'f':
        raise ValueError("Expected a nonempty floating-point feature map")
    if np.shape(changed) != old.shape[1:]:
        raise ValueError("Match the change map to the full feature grid")
    crop, dirty, check = local_window(changed, radius=radius, alignment=alignment)
    if not np.isfinite(old).all():
        return None
    if not dirty.size:
        if local is not None:
            raise ValueError("Skip the local computation for an unchanged input")
        return old.copy()
    patch = np.asarray(local)
    region = (slice(None),) + crop
    if patch.shape != old[region].shape or patch.dtype != old.dtype:
        raise ValueError("Use the planned crop, original dtype and channel count")
    if not check.any() or not np.isfinite(patch).all():
        return None
    if not np.array_equal(patch[:, check], old[region][:, check]):
        return None
    result = old.copy()
    result[region][:, dirty] = patch[:, dirty]
    return result


def axial_peaks(tone, *, threshold, sharpness, excluded=None):
    """Return soft bright and dark responses and a valid five-point mask.

    Use the weaker of horizontal and vertical center-minus-neighbor sums
    for each polarity. Only complete crosses participate. Response at the
    curvature threshold is one half. Both responses are zero off support.
    """
    a = _real(tone)
    t, gain = _real(threshold), _positive(sharpness)
    if a.ndim != 2 or t.ndim or t < 0:
        raise ValueError("Use a scalar field and a nonnegative threshold")
    keep = ~_mask(excluded, a.shape)
    valid = np.zeros_like(keep)
    center = np.s_[1:-1, 1:-1]
    left, right = np.s_[1:-1, :-2], np.s_[1:-1, 2:]
    up, down = np.s_[:-2, 1:-1], np.s_[2:, 1:-1]
    valid[center] = keep[center] & keep[left] & keep[right] & keep[up] & keep[down]
    safe = np.where(keep, a, 0)
    dx = 2*safe[center] - safe[left] - safe[right]
    dy = 2*safe[center] - safe[up] - safe[down]

    def response(sign):
        value = np.minimum(sign*dx, sign*dy)
        out = np.zeros_like(a)
        out[center] = np.exp(-np.logaddexp(0, gain*(t-value)))
        out[~valid] = 0
        return out

    return response(1), response(-1), valid
