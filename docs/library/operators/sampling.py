"""Border sampling, profile estimation and residuals on current-scene features."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _mask, _real


def _axis(coords, size, mode):
    # Clamp the tap indices separately. Clamping the continuous coordinate
    # before computing cubic weights would change the border response.
    x = np.clip(coords, -1, size)
    i = np.floor(x).astype(np.intp)
    t = x-i
    s = 1-t
    if mode == "linear":
        taps = [(0, s), (1, t)]
    else:
        # Keys cubic convolution, coefficient -0.75.
        taps = [(-1, -.75*t*s*s), (0, s*(1+t-1.25*t*t)),
                (1, t*(1+s-1.25*s*s)), (2, -.75*s*t*t)]
    return [(np.clip(i+d, 0, size-1), v) for d, v in taps]


def sample_border(features, xy, *, mode, fixed=None, occluded=None):
    """Inverse sampling at pixel-center xy with replicated borders.

    Use 'linear' or 'cubic'. Return (values, usable). A fixed destination
    or any nonzero tap on an occluded source rejects the entire stencil.
    Rejected sites retain their original features. Both grids are H x W.
    """
    a = _features(features)
    h, w = shape = a.shape[1:]
    grid = _real(xy)
    if grid.shape != (h, w, 2) or mode not in ("linear", "cubic"):
        raise ValueError("Supply H x W x 2 coordinates and linear or cubic mode")
    usable = ~_mask(fixed, shape)
    hidden = _mask(occluded, shape)
    cols = _axis(grid[..., 0], w, mode)
    rows = _axis(grid[..., 1], h, mode)
    out = np.zeros_like(a)
    for j, wy in rows:
        for i, wx in cols:
            usable &= ~((wx != 0) & (wy != 0) & hidden[j, i])
            out += a[:, j, i]*(wx*wy)
    out[:, ~usable] = a[:, ~usable]
    return out, usable


def section_profile(features, position, donors, knots, query, *, width, minimum):
    """Estimate a channel profile on a scalar coordinate from visible donors.

    For each knot use the channel medians strictly within the specified
    half-width. Return (interpolated values, knot medians, donor counts).
    Values beyond the knots hold the nearest endpoint.
    """
    a = _features(features)
    pos, k, q = map(_real, (position, knots, query))
    shape = a.shape[1:]
    mask = _mask(donors, shape)
    if pos.shape != shape or k.ndim != 1 or len(k) < 2 or (np.diff(k) <= 0).any():
        raise ValueError("Use H x W positions and at least two increasing knots")
    if isinstance(minimum, bool) or not isinstance(minimum, (int, np.integer)) or minimum < 1:
        raise ValueError("Use a positive integer minimum")
    half = _positive(width)
    counts, medians = [], []
    for center in k:
        selected = mask & (np.abs(pos-center) < half)
        n = np.count_nonzero(selected)
        if n < minimum:
            raise ValueError("Insufficient donors at a profile knot")
        counts.append(n)
        medians.append(np.median(a[:, selected], axis=1))
    table = np.stack(medians, axis=1)
    values = np.stack([np.interp(q, k, row) for row in table])
    return values, table, np.asarray(counts)


def robust_loss(reference, observed, region, *, scale, quadratic):
    """Weighted mean of a smooth absolute penalty plus a quadratic term.

    Return (loss, derivative with respect to observed features). The
    per-channel cost for residual d is hypot(d, scale) - scale +
    quadratic*d**2. Zero weights exclude sites from normalization too.
    """
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use matching C x H x W features")
    m = _region(region, a.shape[1:])
    s, coeff = _positive(scale), _real(quadratic)
    if not m.any() or coeff.ndim or coeff < 0:
        raise ValueError("Use nonempty weights and a nonnegative quadratic coefficient")
    w = m/m.max()
    w /= w.sum()*len(a)
    d = np.subtract(b, a, out=np.zeros_like(a), where=m > 0)
    length = np.hypot(d, s)
    # Rationalize the difference to avoid cancellation near zero.
    cost = d*((d/length)/(1+s/length) + coeff*d)
    return float(np.sum(w*cost)), w*(d/length + 2*coeff*d)

