"""Feature windows, narrow occlusions and local detail measurements."""
import numpy as np

from .bands import _average, _positive
from .flight import _features, _mask, _real


def window_union(x, y, bounds, *, feather, fixed=None):
    """Combine rectangular selections using a smooth exterior taper.

    Supply two H x W coordinate fields and K rows of left, top, right,
    bottom bounds in the same units. The nearest signed side distance
    sets the taper. Take the maximum across windows, then exclude fixed.
    """
    x, y, boxes = map(_real, (x, y, bounds))
    width = _positive(feather)
    if x.ndim != 2 or x.shape != y.shape or boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Use matching H x W coordinates and K x 4 bounds")
    if np.any(boxes[:, :2] >= boxes[:, 2:]):
        raise ValueError("Use positive rectangle widths and heights")
    out = np.zeros_like(x)
    for left, top, right, bottom in boxes:
        distance = np.minimum(np.minimum(x-left, right-x), np.minimum(y-top, bottom-y))
        t = np.clip(1+distance/width, 0, 1)
        np.maximum(out, t*t*(3-2*t), out=out)
    out[_mask(fixed, x.shape)] = 0
    return out


def pane_weights(clearances, widths, *, obstacles=None, fixed=None):
    """Multiply soft constraints on visibility, then suppress foreground.

    Supply K x H x W signed clearances, positive into the opening, and
    K full transition widths. Optional J x H x W obstacle coverages are
    in [0, 1]. A fixed site always has zero weight.
    """
    d, width = _features(clearances), _real(widths)
    if width.shape != (len(d),) or np.any(width <= 0):
        raise ValueError("Use one positive width per constraint")
    weight = np.clip(.5+d/width[:, None, None], 0, 1).prod(axis=0)
    if obstacles is not None:
        cover = _features(obstacles)
        if cover.shape[1:] != weight.shape or cover.min() < 0 or cover.max() > 1:
            raise ValueError("Use J x H x W obstacle coverages in [0, 1]")
        weight *= (1-cover).prod(axis=0)
    weight[_mask(fixed, weight.shape)] = 0
    return weight


def bridge_columns(features, missing, *, max_gap, fixed=None):
    """Interpolate bounded horizontal runs from their two original neighbors.

    Return (features, filled). Fixed cells block interpolation and cannot
    donate. Keep open, protected and oversized gaps unchanged.
    """
    a = _features(features)
    shape = a.shape[1:]
    if missing is None:
        raise ValueError("Specify a boolean missing mask")
    holes = _mask(missing, shape)
    lock = _mask(fixed, shape)
    if isinstance(max_gap, bool) or not isinstance(max_gap, (int, np.integer)) or max_gap < 1:
        raise ValueError("Use a positive integer gap limit")
    # Stop at a fixed site even when it is marked missing.
    active = holes & ~lock
    w = shape[1]
    x = np.arange(w)
    left = np.maximum.accumulate(np.where(active, -1, x), axis=1)
    right = np.minimum.accumulate(np.where(active, w, x)[:, ::-1], axis=1)[:, ::-1]
    bounded = active & (left >= 0) & (right < w) & (right-left-1 <= max_gap)
    rows, cols = np.nonzero(bounded)
    lo, hi = left[rows, cols], right[rows, cols]
    good = ~(lock[rows, lo] | lock[rows, hi])
    filled = np.zeros(shape, dtype=bool)
    rows, cols, lo, hi = rows[good], cols[good], lo[good], hi[good]
    filled[rows, cols] = True
    t = (cols-lo)/(hi-lo)
    out = a.copy()
    out[:, rows, cols] = (1-t)*a[:, rows, lo]+t*a[:, rows, hi]
    return out, filled


def block_detail(features, axis, *, block, radius, floor, excluded=None):
    """Measure projected high-pass RMS on nonoverlapping blocks.

    Project C channels onto the supplied C-vector. Subtract the local
    mean over valid cells within a clipped square of the given radius.
    Return (RMS, counts), including partial blocks at the bottom and right.
    The floor is added to variance. Unsupported blocks return zero for both.
    """
    a, v = _features(features), _real(axis)
    size = np.asarray(block)
    if v.shape != (len(a),) or not v.any():
        raise ValueError("Supply a nonzero channel projection")
    if size.shape != (2,) or size.dtype.kind not in "iu" or size.min() < 1:
        raise ValueError("Use positive integer block height and width")
    variance = _positive(floor)
    h, w = a.shape[1:]
    valid = ~_mask(excluded, (h, w))
    mean = _average(valid.astype(float), radius)
    signal = np.einsum("c,chw->hw", v, np.where(valid, a, 0))
    high = np.where(valid, signal-mean(signal[None])[0], 0)
    rows = np.arange(0, h, min(int(size[0]), h))
    cols = np.arange(0, w, min(int(size[1]), w))

    def pool(field):
        return np.add.reduceat(np.add.reduceat(field, rows, axis=0), cols, axis=1)

    n = pool(valid.astype(np.int64))
    power = pool(high**2)
    rms = np.sqrt(power/np.maximum(n, 1)+variance)
    return np.where(n > 0, rms, 0), n

