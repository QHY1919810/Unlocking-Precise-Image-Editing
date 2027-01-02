"""Region measurements for color, fine structure and curved outlines."""
import numpy as np

from .bands import _average, _region
from .flight import _features, _real


def opponent_features(rgb, region, *, smoothing, radius):
    """Return intensity, R-G, B-G, local contrast and squared intensity.

    Use normalized C x H x W RGB. Numeric region weights determine both
    neighborhood means. Positive cells retain the scale of their measurements.
    Cells outside the region return zero in all five channels.
    """
    x = _features(rgb)
    if len(x) != 3 or x.min() < 0 or x.max() > 1:
        raise ValueError("Use RGB channels in [0, 1]")
    m = _region(region, x.shape[1:])
    amount = _real(smoothing)
    if amount.ndim or not 0 <= amount <= 1:
        raise ValueError("Use scalar smoothing in [0, 1]")
    local = _average(m, radius)
    filtered = (1-amount)*x+amount*_average(m, 1)(x)
    red, green, blue = filtered
    tone = (red+2*green+blue)/4
    detail = tone-local(tone[None])[0]
    planes = np.stack([tone, red-green, blue-green, detail, tone**2])
    return np.where(m > 0, planes, 0.)


def color_bias_loss(reference, observed, region, *, strength):
    """Return weighted color loss, observation gradient and signed mean errors.

    Reference is a constant C-vector or a matching C x H x W field. Both
    inputs use the same scale. The extra term penalizes spatially coherent
    channel errors. Each channel contributes equally to the sum.
    """
    b = _features(observed)
    a = _real(reference)
    if a.shape == (len(b),):
        a = a[:, None, None]
    elif a.shape != b.shape:
        raise ValueError("Use one target per channel or a matching field")
    m = _region(region, b.shape[1:])
    s = _real(strength)
    if not m.any() or s.ndim or s < 0:
        raise ValueError("Use a nonempty region and nonnegative scalar strength")
    weights = m/m.sum()
    delta = np.subtract(b, a, out=np.zeros_like(b), where=m > 0)
    bias = (weights*delta).sum(axis=(1, 2))
    cost = (weights*delta**2).sum()+s*np.dot(bias, bias)
    gradient = 2*weights*(delta+s*bias[:, None, None])
    return float(cost), gradient, bias


def ellipse_arc(points, center, radii, *, segments):
    """Return clockwise arc coordinates from the top and the full perimeter.

    Use (..., 2) points in (x, y) order, with y increasing downwards.
    Project radially onto an axis-aligned ellipse. Integrate speed by a
    trapezoid table and interpolate cumulative lengths. The center itself
    has no radial direction. Use a multiple of four for quadrant symmetry.
    """
    xy, origin, axes = _real(points), _real(center), _real(radii)
    if xy.shape[-1:] != (2,) or origin.shape != (2,) or axes.shape != (2,) or axes.min() <= 0:
        raise ValueError("Use 2D points, a center and two positive radii")
    if (isinstance(segments, bool) or not isinstance(segments, (int, np.integer))
            or segments < 4 or segments % 4):
        raise ValueError("Use a positive multiple of four segments")
    offset = xy-origin
    if np.any((offset == 0).all(axis=-1)):
        raise ValueError("Exclude points at the ellipse center")
    rx, ry = axes
    theta = np.arctan2(offset[..., 0]/rx, -offset[..., 1]/ry) % (2*np.pi)
    angles = np.linspace(0., 2*np.pi, int(segments)+1)
    speed = np.hypot(rx*np.cos(angles), ry*np.sin(angles))
    distance = np.r_[0., np.cumsum((speed[1:]+speed[:-1])*(np.pi/segments))]
    perimeter = float(distance[-1])
    return np.interp(theta, angles, distance) % perimeter, perimeter

