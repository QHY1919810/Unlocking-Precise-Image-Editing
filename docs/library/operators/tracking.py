"""Visibility, local optimizer warm starts and direction-aware feature updates."""
import numpy as np

from .bands import _region
from .flight import _features, _mask, _real, sample_visible


def contact_masks(body, front, next_body, next_front, flow):
    """Separate exposed and covered background from a changing foreground.

    Boolean masks share an H x W grid. The front layer wins intersections.
    Forward flow has shape H x W x 2 in (dx, dy) cells. Return revealed
    and newly covered background on the fixed grid, then two source masks
    for visible body sites that land behind the front layer or leave the
    frame. Landings use nearest centers with even rounding at ties.
    """
    first = np.asarray(body)
    if first.ndim != 2 or not first.size or first.dtype.kind != 'b':
        raise ValueError("Use boolean spatial masks")
    shape = first.shape
    if any(m is None for m in (front, next_body, next_front)):
        raise ValueError("All four masks are required")
    fg, second, new_fg = (_mask(m, shape) for m in (front, next_body, next_front))
    v = _real(flow)
    if v.shape != shape + (2,):
        raise ValueError("Use forward xy flow per source cell")
    was, now = first | fg, second | new_fg
    y, x = np.indices(shape)
    u, w = np.rint(x + v[..., 0]), np.rint(y + v[..., 1])
    visible = first & ~fg
    valid = (u >= 0) & (w >= 0) & (u < shape[1]) & (w < shape[0])
    inside = visible & valid
    blocked = np.zeros(shape, bool)
    blocked[inside] = new_fg[w[inside].astype(np.intp), u[inside].astype(np.intp)]
    return was & ~now, now & ~was, blocked, visible & ~valid


def seed_moments(first, second, steps, gradient, trusted, *, shift, age,
                 cosine_min, ratio, gain, decay):
    """Shift previous optimizer statistics and gate them against a new gradient.

    Inputs are C x H x W with nonnegative second moments. Use H x W update
    counts, a destination trust mask and integer (dx, dy). Return bounded
    first and second seeds and a boolean mask of eligible destinations.
    """
    a, b, g = map(_features, (first, second, gradient))
    h, w = a.shape[1:]
    k = _real(steps)
    if a.shape != b.shape or a.shape != g.shape or k.shape != (h, w):
        raise ValueError("Match channels, spatial grids and step counts")
    if b.min() < 0 or k.min() < 0 or np.any(k != np.floor(k)):
        raise ValueError("Use nonnegative second moments and integer counts")
    if trusted is None:
        raise ValueError("Supply a destination trust mask")
    ok = _mask(trusted, (h, w)).copy()
    move, bounds = np.asarray(shift), np.asarray(age)
    if any(t.shape != (2,) or t.dtype.kind not in 'iu' for t in (move, bounds)):
        raise ValueError("Use integer xy shifts and a pair of step limits")
    dx, dy = map(int, move)
    lo, hi = map(int, bounds)
    limits = _real(ratio)
    if limits.shape != (2,) or not 0 <= limits[0] < limits[1] or not 1 <= lo <= hi:
        raise ValueError("Check the energy ratio and step range")
    for p in (cosine_min, gain, decay):
        if _real(p).ndim:
            raise ValueError("Expected scalar gate settings")
    if not 0 <= cosine_min < 1 or not 0 < gain <= 1 or not 0 <= decay < 1:
        raise ValueError("Check the cosine threshold, gain and decay")
    if abs(dx) >= w or abs(dy) >= h:
        return np.zeros_like(a), np.zeros_like(b), np.zeros_like(ok)
    y, x = np.ogrid[:h, :w]
    x, y = x - dx, y - dy
    ok &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    a, b, k = a[:, y, x], b[:, y, x], k[y, x]
    power, history = (g*g).mean(0), b.mean(0)
    cosine = (g*a).mean(0) / (np.sqrt(power*(a*a).mean(0)) + 1e-12)
    ok &= (k >= lo) & (k <= hi) & (power > 1e-12) & (cosine > cosine_min)
    ok &= (history > limits[0]*power) & (history < limits[1]*power)
    strength = gain * (1 - decay**k) * ok
    return strength*np.clip(a, -abs(g), abs(g)), strength*np.minimum(b, 2*g*g), ok


def steer_features(features, slope, weights, *, fixed=None):
    """Blend both neighbors along a local slope and restore each vector norm.

    Slope gives the vertical offset for one column to the right. Use
    H x W weights in [0, 1]. Return features and a usable-site mask.
    """
    a = _features(features)
    shape = a.shape[1:]
    tilt = _real(slope)
    if tilt.shape != shape:
        raise ValueError("Supply one slope per cell")
    lock = _mask(fixed, shape)
    rate = _region(weights, shape)
    y, x = np.indices(shape)
    usable = (rate > 0) & ~lock
    neighbors = np.zeros_like(a)
    for side in (-1, 1):
        xy = np.stack((x + side, y + side*tilt), axis=-1)
        v, valid = sample_visible(a, xy, fixed=lock, occluded=lock)
        neighbors += .5*v
        usable &= valid
    mixed = (1 - rate)*a + rate*neighbors
    before, after = (np.linalg.norm(v, axis=0) for v in (a, mixed))
    usable &= (before > 0) & (after > 1e-12)
    out = a.copy()
    out[:, usable] = mixed[:, usable] * (before[usable] / after[usable])
    return out, usable
