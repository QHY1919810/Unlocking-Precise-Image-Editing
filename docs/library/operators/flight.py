"""Scene-independent NumPy feature operators for viewpoint and light changes.

Use one current scene. Features are (channels, height, width). Grids give
source pixel-center coordinates for each destination, starting at (0, 0).
No file I/O, stored frames, trained weights or model dependencies.
"""
import numpy as np


def _real(a):
    a = np.asarray(a)
    if a.dtype.kind not in "iuf" or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected finite real values")
    return a.astype(np.float64, copy=False)


def _features(a):
    a = _real(a)
    if a.ndim != 3:
        raise ValueError("Use a nonempty C x H x W feature map")
    return a


def _mask(a, shape):
    if a is None:
        return np.zeros(shape, dtype=bool)
    m = np.asarray(a)
    if m.shape != shape or m.dtype.kind != "b":
        raise ValueError("Expected a boolean mask matching the spatial grid")
    return m


def _rotation(shape, center, angle):
    dims = np.asarray(shape)
    if dims.shape != (2,) or dims.dtype.kind not in "iu" or np.any(dims <= 0):
        raise ValueError("Use positive integer (height, width)")
    p = _real(center)
    if p.shape != (2,) or _real(angle).ndim:
        raise ValueError("Use a center pair and one roll angle in degrees")
    x0, y0 = p
    y, x = np.ogrid[:dims[0], :dims[1]]
    a = np.deg2rad(float(angle))
    c, s = np.cos(a), np.sin(a)
    return c*(x-x0) - s*(y-y0), s*(x-x0) + c*(y-y0)


def cockpit_grid(shape, center, focal_length, roll, pitch):
    """Inverse pinhole map in pixel units. Return (xy, front_facing).

    Rotate destination rays in the image plane, then pitch about the x axis.
    Positive sampling roll is clockwise on a y-down grid. Angles are degrees.
    """
    u, v = _rotation(shape, center, roll)
    f, theta = _real([focal_length, pitch])
    if np.ndim(f) or f <= 0:
        raise ValueError("Use a positive scalar focal length")
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    den = c + s*v/f
    front = den > 1e-12
    safe = np.where(front, den, 1.)
    a = center[0] + u/safe
    b = center[1] + (v*c - f*s)/safe
    return np.stack((a, b), axis=-1), front


def flyover_grid(shape, center, roll, horizon, travel, wall_slope, wall_cap, transition):
    """Map a rotated road corridor using a ground/wall inverse-depth proxy.

    The corridor axis runs through center[0]. Wall depth grows laterally
    until wall_cap. Across transition=(top, bottom) the ground takes over.
    travel is nonnegative, measured in reciprocal pixels. Returns xy, depth.
    """
    u, v = _rotation(shape, center, roll)
    pars = _real([horizon, travel, wall_slope, wall_cap, *transition])
    if pars.shape != (6,):
        raise ValueError("Supply scalar depth parameters and a transition pair")
    horizon, travel, wall_slope, wall_cap, top, bottom = pars
    if min(travel, wall_slope, wall_cap) < 0 or bottom <= top:
        raise ValueError("Use nonnegative depth parameters and ordered transition limits")
    y = v + center[1]
    ground = y - horizon
    wall = np.minimum(np.abs(u)*wall_slope, wall_cap)
    t = np.clip((y-top)/(bottom-top), 0, 1)
    blend = t*t*(3-2*t)
    depth = np.maximum((1-blend)*np.maximum(ground, wall) + blend*ground, 0)
    scale = 1/(1+travel*depth)
    xy = np.stack((center[0]+u*scale, horizon+ground*scale), axis=-1)
    return xy, depth


def sample_visible(features, xy, *, fixed=None, occluded=None, front=None):
    """Bilinear inverse sampling with separate destination and source masks.

    Return a new feature map and the boolean support of valid moving samples.
    Discard occluded taps and renormalize. Keep original values at fixed or
    unsupported destinations. Inspect unsupported moving sites separately.
    """
    a = _features(features)
    h, w = a.shape[1:]
    grid = _real(xy)
    if grid.shape != (h, w, 2):
        raise ValueError("Use H x W x 2 source coordinates")
    locked = _mask(fixed, (h, w))
    hidden = _mask(occluded, (h, w))
    x, y = grid[..., 0], grid[..., 1]
    valid = ~locked & (x >= -1e-10) & (x <= w-1+1e-10) & (y >= -1e-10) & (y <= h-1+1e-10)
    if front is not None:
        valid &= _mask(front, (h, w))
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    i, j = x.astype(np.intp), y.astype(np.intp)
    dx, dy = x-i, y-j
    values = np.zeros_like(a)
    total = np.zeros((h, w))
    for yy, wy in ((j, 1-dy), (np.minimum(j+1, h-1), dy)):
        for xx, wx in ((i, 1-dx), (np.minimum(i+1, w-1), dx)):
            weight = wy*wx*(~hidden[yy, xx])
            total += weight
            values += a[:, yy, xx]*weight
    valid &= total > 1e-10
    return np.divide(values, total, out=a.copy(), where=valid), valid


def _patches(a):
    # Replicate borders so every coarse location has one 3 x 3 neighborhood.
    w = np.lib.stride_tricks.sliding_window_view(
        np.pad(a, ((0, 0), (1, 1), (1, 1)), mode="edge"), (3, 3), axis=(1, 2))
    return w.transpose(1, 2, 0, 3, 4).reshape(-1, a.shape[0]*9)


def lift_features(coarse, fine, query, ridge):
    """Fit a local 3 x 3 to 2 x 2 patch map from two scales of one source.

    Apply it to a coarse query from that same scene. The weights are temporary.
    Returns C x (2H) x (2W) for a C x H x W query. Use small channel counts.
    """
    low, high, q = map(_features, (coarse, fine, query))
    c, h, w = low.shape
    if high.shape != (c, h*2, w*2) or q.shape[0] != c:
        raise ValueError("Expected matching channels and a twofold reference pair")
    if _real(ridge).ndim or ridge <= 0:
        raise ValueError("Use positive scalar regularization")
    x = _patches(low)
    y = high.reshape(c, h, 2, w, 2).transpose(1, 3, 0, 2, 4).reshape(h*w, 4*c)
    xm, ym = x.mean(0), y.mean(0)
    x = x - xm
    gram = x.T @ x
    energy = gram.diagonal().mean()
    if energy == 0:
        raise ValueError("Reference patches have no variation")
    gram.flat[::gram.shape[0]+1] += ridge*energy
    weights = np.linalg.solve(gram, x.T @ (y-ym))
    out = (_patches(q)-xm) @ weights + ym
    return out.reshape(*q.shape[1:], c, 2, 2).transpose(2, 0, 3, 1, 4).reshape(
        c, 2*q.shape[1], 2*q.shape[2])


def _mean(a, radius):
    """Box average over available neighbors, excluding padding."""
    h, w = a.shape[-2:]
    y, x = np.ogrid[:h, :w]
    top, bottom = np.maximum(y-radius, 0), np.minimum(y+radius+1, h)
    left, right = np.maximum(x-radius, 0), np.minimum(x+radius+1, w)
    integral = np.pad(a.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    sums = (integral[:, bottom, right] - integral[:, top, right]
            - integral[:, bottom, left] + integral[:, top, left])
    return sums/((bottom-top)*(right-left))


def detail_correction(reference, estimate, region, *, radius, floor, gain_bounds, limit):
    """Return a bounded additive feature correction for a relighting step.

    Match high frequencies after scaling by the local RMS ratio. The caller
    chooses the update strength and schedule. floor is a variance floor.
    """
    a, b = _features(reference), _features(estimate)
    if a.shape != b.shape:
        raise ValueError("Use aligned feature maps")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 1:
        raise ValueError("Use a positive integer radius")
    radius = min(int(radius), max(a.shape[-2:]))
    mask = _real(region)
    if mask.shape != a.shape[1:] or mask.min() < 0 or mask.max() > 1:
        raise ValueError("Use a numeric H x W region in [0, 1]")
    pars = _real([floor, limit, *gain_bounds])
    if pars.shape != (4,):
        raise ValueError("Supply a variance floor, limit and two gain bounds")
    floor, limit, lo, hi = pars
    if floor <= 0 or limit <= 0 or not 0 <= lo <= 1 <= hi:
        raise ValueError("Use positive floor and limit with nonnegative gains bracketing one")

    def split(v):
        edge = v - _mean(v, radius)
        power = (edge**2).mean(axis=0, keepdims=True)
        return edge, np.sqrt(_mean(power, radius)+floor)

    guide, base = split(a)
    current, rms = split(b)
    gain = np.clip(rms/base, lo, hi)
    return mask*np.clip(gain*guide-current, -limit, limit)

