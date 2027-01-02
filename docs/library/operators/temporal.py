"""Local refresh and final-step prediction for successive feature maps."""
import numpy as np

from .flight import _features, _mask, _real


def refresh_mask(motion, *, block, halo, protected=None):
    """Pool motion into cells, then expand by a square halo without wrapping.

    Use a 2-D boolean union of moving, newly covered and revealed sites.
    Each block by block square becomes one cell. A protected cell may trim
    the halo but cannot cancel true motion. Return (active, core).
    """
    m = np.asarray(motion)
    if m.dtype.kind != 'b' or m.ndim != 2 or not m.size:
        raise ValueError("Expected a nonempty H x W boolean motion map")
    for value in (block, halo):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("Block size and halo must be integers")
    b, r = int(block), int(halo)
    h, w = m.shape
    if b < 1 or r < 0 or h % b or w % b:
        raise ValueError("Use complete blocks and a nonnegative halo")
    core = m.reshape(h // b, b, w // b, b).any(axis=(1, 3))
    locked = _mask(protected, core.shape)
    active = core
    for axis, n in enumerate(core.shape):
        k = min(r, n - 1)
        if k:
            pad = [(0, 0), (0, 0)]
            pad[axis] = (k, k)
            windows = np.lib.stride_tricks.sliding_window_view(
                np.pad(active, pad), 2*k + 1, axis=axis)
            active = windows.any(axis=-1)
    return core | (active & ~locked), core


def _resize(a, shape):
    # Bilinear sampling at half-pixel centers, with replicated edges.
    for axis, n in enumerate(shape, 1):
        size = a.shape[axis]
        if n == size:
            continue
        pos = ((np.arange(n) + .5) * size / n - .5).clip(0, size - 1)
        lo = np.floor(pos).astype(np.intp)
        t = (pos - lo).reshape((-1, 1) if axis == 1 else (1, -1))
        a = (1 - t)*a.take(lo, axis=axis) + t*a.take(np.minimum(lo + 1, size - 1), axis=axis)
    return a


def terminal_prediction(current, reference, velocity, active, *, sigma,
                        verified_parent=None, fresh=None):
    """Apply a final-step residual to a verified parent or a fresh encoding.

    Supply exactly one base map. Only an independently verified parent
    permits local updates. A fresh encoding forces a full refresh even for
    an empty motion mask. Return (prediction, actual update mask).
    """
    if (verified_parent is None) == (fresh is None):
        raise ValueError("Supply one verified parent or one fresh encoding")
    cold = verified_parent is None
    base = _features(fresh if cold else verified_parent)
    z, ref, v = map(_features, (current, reference, velocity))
    s = _real(sigma)
    if s.ndim or s < 0:
        raise ValueError("Use one nonnegative sigma")
    if z.shape != ref.shape or z.shape != v.shape or len(base) != len(z):
        raise ValueError("Match the working maps and the base channel count")
    shape = base.shape[1:]
    if active is None or any(n < m for n, m in zip(shape, z.shape[1:])):
        raise ValueError("Provide a cell mask at native or increased resolution")
    mask = _mask(active, shape).copy()
    if cold:
        mask.fill(True)
    delta = _resize(z - ref - s*v, shape)
    out = base.copy()
    out[:, mask] += delta[:, mask]
    return out, mask
