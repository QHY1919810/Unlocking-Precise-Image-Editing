"""Structure and fine-detail controls for a single aligned feature field."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _mask, _real, sample_visible


def _gain(value):
    s = _real(value)
    if s.ndim or s < 0:
        raise ValueError("Expected a nonnegative scalar")
    return float(s)


def surface_contrast(features, region, *, strength, protected=None):
    """Increase four-neighbor contrast and restore each vector's original norm.

    Region weights scale updates. A boolean protected mask excludes both
    reads and writes. Skip the outer border, incomplete crosses, zero
    vectors and proposals whose norm is tiny relative to the input.
    Return a new field and the mask of eligible centers.
    """
    a = _features(features)
    m = _region(region, a.shape[1:])
    allowed = ~_mask(protected, m.shape)
    gain = _gain(strength)
    use = np.zeros_like(allowed)
    use[1:-1, 1:-1] = (allowed[1:-1, 1:-1] & allowed[1:-1, :-2]
                       & allowed[1:-1, 2:] & allowed[:-2, 1:-1] & allowed[2:, 1:-1])
    y, x = np.nonzero(use & (m > 0))
    use.fill(False)
    out = a.copy()
    if not y.size:
        return out, use
    v = a[:, y, x]
    neighbors = (.25*a[:, y-1, x] + .25*a[:, y+1, x]
                 + .25*a[:, y, x-1] + .25*a[:, y, x+1])
    candidate = _real(v + (gain*m[y, x])*(v-neighbors))
    old = _real(np.hypot.reduce(v, axis=0))
    new = _real(np.hypot.reduce(candidate, axis=0))
    ok = (old > 0) & (new > 1e-12*old)
    use[y[ok], x[ok]] = True
    if gain and ok.any():
        out[:, use] = (candidate[:, ok]/new[ok])*old[ok]
    return out, use


def sample_structure(features, xy, offset, material, *, side_weight, pull, limit,
                     fixed=None, occluded=None):
    """Sample along a thin structure, then pull toward a material prototype.

    Specify H x W x 2 center coordinates and a constant or per-cell xy
    offset. Use both side samples and the center, with the same positive
    weight below .5 for each side. Require all three samples to be usable.
    Pull in [0, 1] scales a componentwise clipped material difference.
    Return a new field and the usable destination mask.
    """
    a = _features(features)
    grid, delta, target = map(_real, (xy, offset, material))
    if grid.shape != (*a.shape[1:], 2) or delta.shape not in ((2,), grid.shape):
        raise ValueError("Check the xy grid and offset shape")
    if target.shape != (len(a),):
        raise ValueError("Use one material value per feature channel")
    w, s, cap = _positive(side_weight), _gain(pull), _positive(limit)
    if w >= .5 or s > 1:
        raise ValueError("Check the side weight and material pull")
    center, valid = sample_visible(a, grid, fixed=fixed, occluded=occluded)
    total = (1-2*w)*center
    for p in (grid-delta, grid+delta):
        side, ok = sample_visible(a, p, fixed=fixed, occluded=occluded)
        valid &= ok
        total += w*side
    out = a.copy()
    base = total[:, valid]
    out[:, valid] = base + s*np.clip(target[:, None]-base, -cap, cap)
    return out, valid


def _sum9(z):
    h, w = z.shape[-2:]
    pad = np.pad(z, ((0, 0), (1, 1), (1, 1)))
    return sum(pad[:, i:i+h, j:j+w] for i in range(3) for j in range(3))


def detail_loss(reference, observed, region, *, strength):
    """Weighted MSE plus local high-pass error. Return cost and observed gradient.

    Compute each local mean using only supported weights within a clipped
    3 x 3 window. Normalize the loss by channel count and total region mass.
    The gradient includes the transpose of the weighted averaging operator.
    """
    a, b = _features(reference), _features(observed)
    if a.shape != b.shape:
        raise ValueError("Use matching feature shapes")
    m = _region(region, a.shape[1:])
    s = _gain(strength)
    if not m.any():
        raise ValueError("Expected a nonempty region")
    m = m/m.max()
    mass = _sum9(m[None])
    diff = np.subtract(b, a, out=np.zeros_like(b), where=m > 0)
    mean = np.divide(_sum9(diff*m), mass, out=np.zeros_like(diff), where=m > 0)
    high = diff-mean
    norm = m.sum()*len(a)
    cost = np.sum(m*(diff**2 + s*high**2))/norm
    scaled = np.divide(m*high, mass, out=np.zeros_like(high), where=m > 0)
    grad = 2*m*(diff+s*(high-_sum9(scaled)))/norm
    return float(cost), grad

