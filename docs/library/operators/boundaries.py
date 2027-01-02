"""Panel maps, repeated band weights and checks for overlapping proposals."""
import numpy as np

from .bands import _positive, _region
from .flight import _features, _real


def _size(shape):
    dims = np.asarray(shape)
    if dims.shape != (2,) or dims.dtype.kind not in "iu" or dims.min() < 1:
        raise ValueError("Use positive integer height and width")
    return tuple(map(int, dims))


def panel_grid(shape, center, half_size, *, angle, drop, inset, feather):
    """Map a rotating instrument inside a stationary rectangular aperture.

    Use (x, y) pixel centers, (half width, half height) and a pair of inset
    distances. Positive degrees rotate the sampling coordinates clockwise
    on a y-down grid. Subtract drop from rotated y. Return source xy,
    stationary coverage and a mask where clamping affected a covered site.
    """
    h, w = _size(shape)
    c, half, pad = map(_real, (center, half_size, inset))
    if any(v.shape != (2,) for v in (c, half, pad)):
        raise ValueError("Use pairs for center, half size and inset")
    if np.any(pad < 0) or np.any(half <= pad):
        raise ValueError("Insets must leave positive half sizes")
    limit = half-pad
    if np.any(c-limit < 0) or np.any(c+limit > [w-1, h-1]):
        raise ValueError("Keep the inset sampling rectangle on the source grid")
    width = _positive(feather)
    if _real(angle).ndim or _real(drop).ndim:
        raise ValueError("Use scalar angle and drop")
    theta = np.deg2rad(float(angle))
    co, si = np.cos(theta), np.sin(theta)
    y, x = np.ogrid[:h, :w]
    dx, dy = x-c[0], y-c[1]
    uv = np.stack((co*dx-si*dy, si*dx+co*dy-float(drop)), axis=-1)
    bounded = np.clip(uv, -limit, limit)
    alpha = (np.clip(.5+(half[0]-np.abs(dx))/width, 0, 1)
             * np.clip(.5+(half[1]-np.abs(dy))/width, 0, 1))
    return bounded+c, alpha, (alpha > 0) & np.any(bounded != uv, axis=-1)


def stripe_weights(coordinate, region, first, second, *, width):
    """Normalize two Gaussian stripe families and report their separation.

    Coordinate is a scalar H x W field. Each center vector defines one
    family. The raw response at distance d is exp(-(d/width)**2).
    Separation is total variation distance between the two spatial weights.
    """
    x = _real(coordinate)
    if x.ndim != 2:
        raise ValueError("Use a two-dimensional coordinate field")
    m = _region(region, x.shape)
    scale = _positive(width)

    def family(centers):
        levels = _real(centers)
        if levels.ndim != 1:
            raise ValueError("Supply a nonempty vector of stripe centers")
        result = np.zeros_like(x)
        with np.errstate(over="ignore", under="ignore"):
            for level in levels:
                result += np.exp(-((x-level)/scale)**2)
        result *= m
        mass = result.sum()
        if mass < 1e-12:
            raise ValueError("Insufficient visible stripe support")
        return result/mass

    a, b = family(first), family(second)
    return a, b, float(.5*np.sum(np.abs(a-b)))


def tile_taper(shape, bounds, *, margin, width):
    """Construct separable overlap weights for one tile in a larger grid.

    Bounds are (top, bottom, left, right) with exclusive ends. At internal
    edges use clip((distance to edge cell - margin) / width, 0, 1).
    Leave edges on the outer canvas untapered.
    """
    h, w = _size(shape)
    box = np.asarray(bounds)
    if box.shape != (4,) or box.dtype.kind not in "iu":
        raise ValueError("Use four integer bounds")
    top, bottom, left, right = map(int, box)
    if not (0 <= top < bottom <= h and 0 <= left < right <= w):
        raise ValueError("Tile must be nonempty and inside the canvas")
    if _real(margin).ndim or margin < 0:
        raise ValueError("Use a nonnegative margin")
    ramp = _positive(width)

    def axis(start, stop, size):
        index = np.arange(stop-start, dtype=float)
        weight = np.ones_like(index)
        if start:
            weight *= np.clip((index-margin)/ramp, 0, 1)
        if stop < size:
            weight *= np.clip((index[::-1]-margin)/ramp, 0, 1)
        return weight

    return axis(top, bottom, h)[:, None]*axis(left, right, w)


def overlap_error(tiles, shape):
    """Return RMS pairwise disagreement and total pair weight at each cell.

    Tiles use (top, left, C x H x W change, H x W weights). For each
    unordered pair use the product of its weights. A zero pair weight means
    no comparison is available, even when the error field also reads zero.
    """
    h, w = _size(shape)
    total = np.zeros((h, w))
    pairs = np.zeros_like(total)
    variance_sum = np.zeros_like(total)
    mean = None
    for top, left, change, weights in tiles:
        loc = np.asarray((top, left))
        if loc.dtype.kind not in "iu" or loc.shape != (2,) or loc.min() < 0:
            raise ValueError("Use nonnegative integer tile origins")
        y, x = map(int, loc)
        a = _features(change)
        c, rows, cols = a.shape
        if y+rows > h or x+cols > w:
            raise ValueError("Tile extends beyond the canvas")
        if mean is None:
            mean = np.zeros((c, h, w))
        if len(mean) != c:
            raise ValueError("Channel counts must agree")
        weight = _region(weights, (rows, cols))
        sl = np.s_[y:y+rows, x:x+cols]
        previous = total[sl]
        product = previous*weight
        updated = previous+weight
        ratio = np.divide(weight, updated, out=np.zeros_like(weight), where=updated > 0)
        local = mean[:, sl[0], sl[1]]
        delta = np.subtract(a, local, out=np.zeros_like(a), where=weight > 0)
        # Weighted online variance avoids subtracting two large raw moments.
        shared = product > 0
        increment = np.zeros_like(weight)
        increment[shared] = np.mean(delta[:, shared]**2, axis=0)
        variance_sum[sl] += previous*ratio*increment
        local += delta*ratio
        pairs[sl] += product
        total[sl] = updated
    if mean is None:
        raise ValueError("Supply at least one tile")
    error = np.divide(total*variance_sum, pairs, out=np.zeros_like(total), where=pairs > 0)
    return np.sqrt(error), pairs

