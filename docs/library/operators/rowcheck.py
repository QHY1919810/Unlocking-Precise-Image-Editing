"""Compare paired measurements offline. No projection or cache operations."""
import numpy as np


def _site(site):
    required = {"lineage", "weights", "operation", "stage", "branch", "step",
                "block", "layout", "schedule", "backend", "conditioning"}
    if type(site) is not dict or set(site) != required:
        raise ValueError("Provide the complete measurement context")
    for name, item in site.items():
        if name in ("step", "block"):
            if type(item) is not int or item < 0:
                raise ValueError("Use nonnegative integer step and block indices")
        elif type(item) is not str or not item.strip():
            raise ValueError("Use nonempty context labels")


def _sample(ids, bits, size):
    rows = np.asarray(ids)
    values = np.asarray(bits)
    if (rows.ndim != 1 or rows.dtype.kind not in "iu"
            or any(type(i) in (bool, np.bool_) for i in ids)
            or (rows.size and (int(rows.min()) < 0 or int(rows.max()) >= size))
            or len(np.unique(rows)) != rows.size):
        raise ValueError("Use distinct integer indices within the grid")
    if (values.ndim != 2 or values.shape[0] != rows.size or not values.shape[1]
            or values.dtype != np.uint16):
        raise ValueError("Use a uint16 matrix of raw bfloat16 words")
    return rows.astype(np.intp, copy=False), values


def compare_rows(reference_ids, reference_bits, current_ids, current_bits, *,
                 grid_size, reference_site, current_site):
    """Partition observed grid positions by exact finite bfloat16 input equality.

    Both captures must refer to the same independently verified context.
    Return sorted indices in five disjoint groups. Unsampled positions
    remain unknown. The result cannot authorize skipping computation.
    """
    _site(reference_site)
    _site(current_site)
    if reference_site != current_site:
        raise ValueError("Mismatched observation context")
    if type(grid_size) is not int or not 0 < grid_size <= np.iinfo(np.intp).max:
        raise ValueError("Use a positive grid size representable by a local index")
    left, a = _sample(reference_ids, reference_bits, grid_size)
    right, b = _sample(current_ids, current_bits, grid_size)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Mismatched channel counts")
    shared, i, j = np.intersect1d(left, right, assume_unique=True, return_indices=True)
    x, y = a[i], b[j]
    bad = np.any(((x & 0x7f80) == 0x7f80) | ((y & 0x7f80) == 0x7f80), axis=1)
    equal = np.all(x == y, axis=1)
    return {
        "exact": shared[equal & ~bad],
        "different": shared[~equal & ~bad],
        "nonfinite": shared[bad],
        "reference_only": np.setdiff1d(left, right),
        "current_only": np.setdiff1d(right, left),
    }
