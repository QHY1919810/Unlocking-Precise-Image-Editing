"""Region-weighted losses and derivatives with respect to observed features."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _real


def _inputs(reference, observed, region):
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use matching C x H x W arrays")
    m = _region(region, a.shape[1:])
    if not m.any():
        raise ValueError("Choose a nonempty region")
    return a, b, m


def shift_loss(reference, observed, region, *, dx, dy=0):
    """Compare destination cells to displaced source taps.

    A positive dx moves a mark right. Supply one dx or one per destination
    row. dy is an integer vertical shift. For fractional dx, interpolate
    squared errors. Require full support for each included destination.
    Return loss, gradient and the fraction of requested weight compared.
    """
    a, b, m = _inputs(reference, observed, region)
    h, w = m.shape
    shift = _real(dx)
    if shift.ndim == 0:
        shift = np.full(h, shift)
    if shift.shape != (h,) or isinstance(dy, bool) or not isinstance(dy, (int, np.integer)):
        raise ValueError("Use a scalar or H shifts and one integer dy")
    if abs(int(dy)) >= h:
        raise ValueError("No overlapping rows")
    y = np.arange(h)-int(dy)
    x = np.arange(w)[None, :]-shift[:, None]
    valid = ((y >= 0) & (y < h))[:, None] & (x >= 0) & (x <= w-1)
    mass = (m*valid).sum()
    if mass == 0:
        raise ValueError("No supported comparisons")
    weights = m*valid/mass
    y = y.clip(0, h-1)[:, None]
    x = x.clip(0, w-1)
    left = x.astype(np.intp)
    t = x-left
    d0 = np.subtract(b, a[:, y, left], out=np.zeros_like(b), where=weights > 0)
    d1 = np.subtract(b, a[:, y, np.minimum(left+1, w-1)],
                     out=np.zeros_like(b), where=(weights > 0) & (t > 0))
    cost = weights*((1-t)*d0**2+t*d1**2)
    grad = 2*weights*((1-t)*d0+t*d1)
    return float(cost.sum()), grad, float(mass/m.sum())


def palette_loss(reference, observed, region, *, radius, strength, saturated=False):
    """Penalize color errors with an optional smooth term on full-weight cells.

    Reference channels lie in [0, 1]. With saturated=True, overshoot above
    an exact white channel target is free. The derivative is with respect
    to observed values only. Return loss and gradient.
    """
    a, b, m = _inputs(reference, observed, region)
    if a.min() < 0 or a.max() > 1 or not isinstance(saturated, (bool, np.bool_)):
        raise ValueError("Use normalized reference values and a boolean saturation flag")
    r, s = _positive(radius), _real(strength)
    if s.ndim or s < 0:
        raise ValueError("Use a nonnegative scalar strength")
    delta = np.subtract(b, a, out=np.zeros_like(b), where=m > 0)
    if saturated:
        delta = np.where((a == 1) & (delta > 0), 0., delta)
    power = (delta**2).sum(axis=0)
    smooth = np.hypot(np.sqrt(power), r)
    extra = s*(m == 1)
    weights = m/m.sum()
    # Rationalized form of sqrt(power + r**2) - r near zero.
    cost = power+extra*(power/(smooth+r))
    grad = weights*(2+extra/smooth)*delta
    return float((weights*cost).sum()), grad


def ramp_loss(observed, coordinate, region, *, intercept, slope):
    """Measure a linear tone ramp in a scalar field along a supplied coordinate.

    Return weighted MSE, gradient and its decomposition into mean level,
    slope and remaining spatial variation. All three terms use squared
    tone units. The fit is restricted to cells with positive coverage.
    """
    a, u = _real(observed), _real(coordinate)
    if a.ndim != 2 or a.shape != u.shape:
        raise ValueError("Use two matching H x W fields")
    m = _region(region, a.shape)
    offset, rate = _real(intercept), _real(slope)
    if not m.any() or offset.ndim or rate.ndim:
        raise ValueError("Choose a nonempty region and scalar coefficients")
    weights = m/m.sum()
    active = m > 0
    local = np.subtract(u, u[active][0], out=np.zeros_like(u), where=active)
    du = local-(weights*local).sum()
    var = (weights*du**2).sum()
    if var <= 0:
        raise ValueError("The region must span distinct coordinates")
    error = np.zeros_like(a)
    error[active] = (a[active]-offset)-rate*u[active]
    mean = (weights*error).sum()
    drift = (weights*(error-mean)*du).sum()/var
    rest = error-mean-drift*du
    parts = dict(level=float(mean**2), slope=float(drift**2*var),
                 residual=float((weights*rest**2).sum()))
    return float((weights*error**2).sum()), 2*weights*error, parts

