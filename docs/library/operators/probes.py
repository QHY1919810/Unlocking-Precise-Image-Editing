"""Plan diagnostic samples outside changed regions on a rectangular grid."""
import numpy as np


def _integer(value, lower):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or value < lower):
        raise ValueError("Invalid integer setting")
    return int(value)


def _grid(mask):
    a = np.asarray(mask)
    if a.ndim != 2 or not a.size or a.dtype.kind != 'b':
        raise ValueError("Use a nonempty boolean H x W grid")
    return a


def packed_counts(masks, *, block):
    """Count distinct changed cells per complete (height, width) block.

    Supply one or more aligned masks. A positive count excludes a block,
    even if just one cell changed. Repeated coverage counts only once.
    """
    if np.shape(block) != (2,):
        raise ValueError("Supply block height and width")
    bh, bw = (_integer(v, 1) for v in block)
    union = None
    for mask in masks:
        a = _grid(mask)
        if union is None:
            union = a.copy()
        elif a.shape != union.shape:
            raise ValueError("Align the input masks before packing")
        else:
            union |= a
    if union is None:
        raise ValueError("Supply at least one mask")
    h, w = union.shape
    if h % bh or w % bw:
        raise ValueError("Use complete blocks on both axes")
    return union.reshape(h//bh, bh, w//bw, bw).sum(axis=(1, 3), dtype=np.int64)


def boundary_rows(excluded, *, radius, row_bytes, budget_bytes):
    """Return sorted local raster indices, shell distances and payload bytes.

    Visit Chebyshev shells from the inside out. Spread a partial allocation
    across the shell in raster order. The price per index must include all
    observations paired at that location and their shared index.
    """
    taken = _grid(excluded).copy()
    width = _integer(radius, 0)
    stride = _integer(row_bytes, 1)
    remaining = _integer(budget_bytes, 0) // stride
    distance = np.zeros(taken.shape, dtype=np.intp)
    h, w = taken.shape
    for depth in range(1, min(width, max(h, w) - 1) + 1):
        if not remaining:
            break
        pad = np.pad(taken, 1)
        grown = np.zeros_like(taken)
        for i in range(3):
            for j in range(3):
                grown |= pad[i:i+h, j:j+w]
        ids = np.flatnonzero(grown & ~taken)
        n = min(remaining, len(ids))
        if not n:
            break
        if n < len(ids):
            # Midpoints of equal-length intervals in the ordered shell.
            picks = ((2*k + 1)*len(ids)//(2*n) for k in range(n))
            ids = ids[np.fromiter(picks, dtype=np.intp, count=n)]
        distance.flat[ids] = depth
        remaining -= n
        taken = grown
    rows = np.flatnonzero(distance)
    return rows, distance.ravel()[rows], len(rows)*stride
