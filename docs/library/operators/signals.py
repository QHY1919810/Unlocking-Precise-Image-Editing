"""Read-only signal measurements. Arrays use channel-first order for images."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _real


def _pair(reference, observed):
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use matching C x H x W arrays")
    return a, b


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("Expected an integer")
    return int(value)


def phase_loss(reference, observed, *, dx, modes):
    """Return low-band periodic shift MSE and its gradient w.r.t. observed.

    Positive dx means a rightward shift, scalar or one per row. Count DC as
    the first mode. Omit the Nyquist bin for fractional shifts at even widths.
    """
    a, b = _pair(reference, observed)
    _, h, w = a.shape
    d, k = _real(dx), _integer(modes)
    if d.shape not in ((), (h,)) or not 1 <= k <= w//2 + 1:
        raise ValueError("Check the row offsets and one-sided mode count")
    nyquist = w % 2 == 0 and k == w//2 + 1
    if nyquist and np.any(d != np.rint(d)):
        raise ValueError("Drop the Nyquist mode for fractional shifts")

    angle = -2*np.pi*(d % w)[..., None]*np.arange(k)/w
    phase = np.exp(1j*angle)
    if nyquist:
        phase[..., -1] = np.where(d % 2 == 0, 1., -1.)
    delta = np.fft.rfft(b, norm="ortho")
    delta[..., :k] -= np.fft.rfft(a, norm="ortho")[..., :k]*phase
    delta[..., k:] = 0
    weight = np.full(k, 2.)
    weight[0] = 1.
    if nyquist:
        weight[-1] = 1.
    loss = np.sum(weight*np.abs(delta[..., :k])**2)/a.size
    grad = np.fft.irfft(delta, n=w, norm="ortho")*(2/a.size)
    return float(loss), grad


def stroke_alignment(reference, observed, region, *, target, block, floor):
    """Return cosine, norm ratio and mean local agreement of gaps from white.

    Images and spatial weights are in [0, 1]. Target is the desired positive
    gap ratio. Floor has units of squared intensity. Average supported blocks
    equally, including partial edge blocks. A blank pair contributes no block.
    """
    a, b = _pair(reference, observed)
    if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
        raise ValueError("Use intensities in [0, 1]")
    m = _region(region, a.shape[1:])
    t, f, size = _positive(target), _positive(floor), _integer(block)
    if size < 1:
        raise ValueError("Use positive block size")
    x, y = 1-a, 1-b
    xx, yy, xy = (m*z.mean(axis=0) for z in (x*x, y*y, x*y))
    u, v = np.sqrt(xx.sum()), np.sqrt(yy.sum())
    if min(u, v) == 0:
        raise ValueError("Both images need nonzero supported contrast")

    def pool(z):
        rows = np.add.reduceat(z, np.arange(0, z.shape[0], size), axis=0)
        return np.add.reduceat(rows, np.arange(0, z.shape[1], size), axis=1)

    base, strength, cross, mass = map(pool, (xx, yy, xy, m))
    active = (base + strength) > 0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        regularizer = f*mass[active]
        lo, hi = regularizer/t, regularizer*t
        denom = np.sqrt(base[active]+lo)*np.sqrt(strength[active]+hi)
        local = (cross[active]+regularizer)/denom
    if min(lo.min(), hi.min()) <= 0 or not np.isfinite([denom, local]).all():
        raise ValueError("Rescale the floor or target")
    return float(xy.sum()/(u*v)), float(v/u), float(local.mean())


def curvature_spread(tone, support, *, axis):
    """Population std of second differences and number of valid triples.

    Use a 2D scalar field and a matching boolean mask. Require all three
    consecutive samples inside support. Axis 1 is horizontal, 0 vertical.
    """
    a, m = _real(tone), np.asarray(support)
    axis = _integer(axis)
    if a.ndim != 2 or m.shape != a.shape or m.dtype.kind != "b" or axis not in (0, 1):
        raise ValueError("Check the field, boolean mask and spatial axis")
    if axis == 0:
        a, m = a.T, m.T
    keep = m[:, :-2] & m[:, 1:-1] & m[:, 2:]
    if not keep.any():
        raise ValueError("No complete triples in support")
    left, mid, right = a[:, :-2][keep], a[:, 1:-1][keep], a[:, 2:][keep]
    return float(np.std((right-mid)-(mid-left))), len(mid)

