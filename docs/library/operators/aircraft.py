"""Local light, prediction alignment, line detail and projected ring geometry."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _mask, _real


def airlight_delta(features, lit, shaded, distant, facing, region, *,
                   contrast, clearing, protected=None):
    """Return (change, tone, veil) using three current-scene reference patches.

    Tone is lit minus shaded. Veil is distant minus the midpoint of the two.
    Signed facing in [-1, 1] modulates the tone. Boolean protected sites
    are excluded from the three reference masks and receive zero change.
    """
    a = _features(features)
    shape = a.shape[1:]
    lock = _mask(protected, shape)
    side = _real(facing)
    weight = _region(region, shape)
    if side.shape != shape or np.abs(side).max() > 1:
        raise ValueError("Use H x W facing values in [-1, 1]")
    gains = _real([contrast, clearing])
    if gains.shape != (2,) or gains.min() < 0:
        raise ValueError("Use nonnegative scalar gains")

    def average(mask):
        use = _mask(mask, shape) & ~lock
        if not use.any():
            raise ValueError("Each reference needs an unprotected sample")
        return a[:, use].mean(axis=1)

    light, dark = average(lit), average(shaded)
    tone = light-dark
    veil = average(distant)-.5*(light+dark)
    delta = gains[0]*tone[:, None, None]*side-gains[1]*veil[:, None, None]
    return delta*np.where(lock, 0, weight), tone, veil


def align_shifted(base, shifted, weight, *, dx, dy, fixed=None):
    """Align an auxiliary prediction translated by (dx, dy) and blend it.

    Positive shifts moved the auxiliary input right and down. Return
    (result, support). Unavailable margins and fixed destinations retain
    the base prediction. Support describes geometry even at zero weight.
    """
    a, b = _features(base), _features(shifted)
    if a.shape != b.shape:
        raise ValueError("Use matching C x H x W features")
    h, w = shape = a.shape[1:]
    m = _region(weight, shape)
    lock = _mask(fixed, shape)
    if any(isinstance(d, bool) or not isinstance(d, (int, np.integer)) for d in (dx, dy)):
        raise ValueError("Use integer offsets")
    dx, dy = int(dx), int(dy)
    out = a.copy()
    ok = np.zeros(shape, dtype=bool)
    if abs(dx) < w and abs(dy) < h:
        y, x = np.ogrid[:h, :w]
        ok = ~lock & (x+dx >= 0) & (x+dx < w) & (y+dy >= 0) & (y+dy < h)
        j, i = np.nonzero(ok & (m > 0))
        t = m[j, i]
        out[:, j, i] = (1-t)*a[:, j, i]+t*b[:, j+dy, i+dx]
    return out, ok


def line_residual(features, region, *, direction, ridge):
    """Extract detail along horizontal or vertical chains of supported sites.

    Return the solution of (L + ridge I) u = L features, where L is the
    line graph Laplacian with the smaller endpoint weight on each edge.
    Zero weights break chains. Isolated cells return zero. No wraparound.
    """
    a = _features(features)
    m = _region(region, a.shape[1:])
    penalty = _positive(ridge)
    if penalty < 1e-12:
        raise ValueError("Use ridge >= 1e-12 for numerical stability")
    if direction not in ("horizontal", "vertical"):
        raise ValueError("Choose horizontal or vertical")
    if direction == "vertical":
        a, m = a.swapaxes(1, 2), m.T
    edges = np.minimum(m[:, :-1], m[:, 1:])
    diag = np.full(m.shape, penalty)
    diag[:, :-1] += edges
    diag[:, 1:] += edges
    rhs = np.zeros_like(a)
    diff = np.subtract(a[:, :, 1:], a[:, :, :-1],
                       out=np.zeros_like(a[:, :, 1:]), where=edges > 0)
    rhs[:, :, :-1] -= diff*edges
    rhs[:, :, 1:] += diff*edges

    # Eliminate the lower diagonal on all independent lines at once.
    for i in range(1, m.shape[1]):
        factor = edges[:, i-1]/diag[:, i-1]
        diag[:, i] -= factor*edges[:, i-1]
        rhs[:, :, i] += factor*rhs[:, :, i-1]
    rhs[:, :, -1] /= diag[:, -1]
    for i in range(m.shape[1]-2, -1, -1):
        rhs[:, :, i] += edges[:, i]*rhs[:, :, i+1]
        rhs[:, :, i] /= diag[:, i]
    return rhs.swapaxes(1, 2) if direction == "vertical" else rhs


def project_ring(angles, radius, center, axes, *, depth):
    """Project polar points on a tilted plane into image xy coordinates.

    Angles increase clockwise from the right in degrees. Radius is relative
    to the supplied positive horizontal and vertical scales. Angles and
    radii broadcast. Return shape (..., 2). Reject points at or behind
    the projection horizon, including denominators less than 1e-8.
    """
    theta, r, c, scale, slope = map(_real, (angles, radius, center, axes, depth))
    if c.shape != (2,) or scale.shape != (2,) or scale.min() <= 0 or slope.ndim or r.min() < 0:
        raise ValueError("Check center, positive axes, scalar depth and nonnegative radii")
    phi = np.deg2rad(theta)
    u, v = r*np.cos(phi), r*np.sin(phi)
    den = 1-slope*v
    if np.any(den < 1e-8):
        raise ValueError("Projection reaches the horizon")
    return c+np.stack((u/den, v/den), axis=-1)*scale

