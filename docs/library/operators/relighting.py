"""Feature lighting changes and diagnostics on aligned current-scene arrays."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _mask, _mean, _real


def transition_delta(features, first, second, before, after, region, *, fixed=None):
    """Shift a two-material transition while retaining additive markings.

    First and second weight the endpoint samples. Before and after are
    fractions of the second material. Return (change, endpoint difference).
    Fixed cells supply no samples and receive zero change.
    """
    a = _features(features)
    shape = a.shape[1:]
    lock = _mask(fixed, shape)
    old, new, gain = (_region(m, shape) for m in (before, after, region))

    def center(mask):
        m = np.where(lock, 0, _region(mask, shape))
        if not m.any():
            raise ValueError("Each endpoint needs a visible reference")
        w = m/m.max()
        return np.einsum("chw,hw->c", a, w/w.sum())

    direction = center(second)-center(first)
    change = np.where(lock, 0, gain*(new-old))
    return direction[:, None, None]*change, direction


def line_cast_residual(change, reference, region, *, direction, ridge, fixed=None):
    """Remove a regularized projection onto a per-line reference direction.

    Return (weighted residual, reference vectors, supported lines). Each
    horizontal row or vertical column has one C-vector. Unsupported lines
    and fixed sites contribute zero. A supported zero vector passes the
    weighted change unchanged.
    """
    a = _features(change)
    shape = a.shape[1:]
    lock = _mask(fixed, shape)
    donors = np.where(lock, 0, _region(reference, shape))
    gain = np.where(lock, 0, _region(region, shape))
    penalty = _positive(ridge)
    if direction not in ("horizontal", "vertical"):
        raise ValueError("Choose horizontal or vertical")
    if direction == "vertical":
        a, donors, gain = a.swapaxes(1, 2), donors.T, gain.T
    peak = donors.max(axis=1, keepdims=True)
    ok = peak[:, 0] > 0
    weights = donors/np.where(peak > 0, peak, 1)
    totals = weights.sum(axis=1, keepdims=True)
    weights /= np.where(totals > 0, totals, 1)
    axis = np.einsum("cij,ij->ic", a, weights)
    active = np.where(ok[:, None] & (gain > 0), a, 0)
    dot = np.einsum("cij,ic->ij", active, axis)
    scale = dot/((axis**2).sum(axis=1, keepdims=True)+penalty)
    residual = (active-axis.T[:, :, None]*scale)*gain
    if direction == "vertical":
        residual = residual.swapaxes(1, 2)
    return residual, axis, ok


def _box_pair(weight, radius):
    # A weighted mean has a different transpose at irregular boundaries.
    h, w = weight.shape
    y, x = np.ogrid[:h, :w]
    height = np.minimum(y+radius+1, h)-np.maximum(y-radius, 0)
    width = np.minimum(x+radius+1, w)-np.maximum(x-radius, 0)
    area = height*width
    density = _mean(weight[None], radius)[0]
    if np.any((weight > 0) & (density < 1e-10)):
        raise ValueError("Trim negligible support before measuring detail")
    mass = np.where(weight > 0, density*area, 1)

    def average(a):
        return _mean(a*weight, radius)*area/mass

    def transpose(b):
        return _mean(b/mass, radius)*area*weight

    return average, transpose


def multiband_loss(reference, observed, weight, *, detail, chroma, smooth):
    """Return weighted reconstruction loss and its observed-feature gradient.

    Add squared errors for the residual, its 3 x 3 high pass, channel
    deviations from the channel mean, and its 5 x 5 low pass. Positive
    weights enter both local averaging and global loss normalization.
    """
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use matching C x H x W arrays")
    gains = _real([detail, chroma, smooth])
    if gains.shape != (3,) or gains.min() < 0:
        raise ValueError("Use three nonnegative scalar gains")
    m = _real(weight)
    if m.shape != a.shape[1:] or m.min() < 0 or not m.any():
        raise ValueError("Use nonnegative H x W weights with positive support")
    m = m/m.max()
    w = m/(len(a)*m.sum())
    d = np.subtract(b, a, out=np.zeros_like(a), where=m > 0)
    short, back_short = _box_pair(m, 1)
    long, back_long = _box_pair(m, 2)
    high = d-short(d)
    color = d-d.mean(axis=0)
    low = long(d)
    p, q, r = gains
    loss = np.sum(w*(d*d+p*high**2+q*color**2+r*low**2))
    grad = w*(d+q*color)+p*(w*high-back_short(w*high))+r*back_long(w*low)
    return float(loss), 2*grad

