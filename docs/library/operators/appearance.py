"""Local feature alignment and tone control on channel-first NumPy arrays."""
import numpy as np

from .flight import _features, _mean, _real


def _weights(mask, shape):
    m = np.asarray(mask)
    m = m.astype(float) if m.dtype.kind == "b" else _real(m)
    if m.shape != shape or not m.size or np.any((m < 0) | (m > 1)):
        raise ValueError("Use H x W spatial weights in [0, 1]")
    return m


def _scalar(value, *, positive=False):
    v = _real(value)
    if v.ndim or v < 0 or (positive and v == 0):
        raise ValueError("Invalid scalar control")
    return float(v)


def _shift(a, dx, dy):
    """At (x, y), return the sample at (x+dx, y+dy), zero outside."""
    h, w = a.shape[-2:]
    out = np.zeros_like(a)
    if abs(dx) < w and abs(dy) < h:
        x0, x1 = max(-dx, 0), min(w-dx, w)
        y0, y1 = max(-dy, 0), min(h-dy, h)
        out[..., y0:y1, x0:x1] = a[..., y0+dy:y1+dy, x0+dx:x1+dx]
    return out


def align_detail(reference, estimate, region, *, search, sharpness, penalty, floor):
    """Align estimate to reference with a soft mixture of nearby samples.

    Return updated features and the largest mixture weight at each site.
    Search is a square radius in cells. Zero-weight sites are excluded from
    matching, sampling and writing. No match gives zero peak and no update.
    """
    a, b = _features(reference), _features(estimate)
    if a.shape != b.shape:
        raise ValueError("Aligned feature grids must have matching shapes")
    _, h, w = a.shape
    m = _weights(region, (h, w))
    if type(search) is not int or search < 0:
        raise ValueError("Use a nonnegative integer search radius")
    scale = _scalar(sharpness, positive=True)
    cost = _scalar(penalty)
    eps = _scalar(floor, positive=True)
    active = m > 0
    support = _mean(active[None].astype(float), 3)

    def unit_detail(v):
        local = _mean(np.where(active, v, 0), 3)
        smooth = np.divide(local, support, out=local, where=support > 0)
        high = np.where(active, v-smooth, 0)
        norm = np.linalg.norm(high, axis=0)
        good = norm > eps
        return high/np.maximum(norm, eps), good

    ref, ref_ok = unit_detail(a)
    est, est_ok = unit_detail(b)
    best = np.full((h, w), -np.inf)
    mass = np.zeros((h, w))
    delta = np.zeros_like(b)
    ry, rx = min(search, h-1), min(search, w-1)
    for dy in range(-ry, ry+1):
        for dx in range(-rx, rx+1):
            valid = ref_ok & _shift(est_ok, dx, dy)
            if not valid.any():
                continue
            similarity = np.sum(ref * _shift(est, dx, dy), axis=0)
            count = _mean(valid[None].astype(float), 1)[0]
            score = _mean(np.where(valid, similarity, 0)[None], 1)[0]
            score = scale * score[valid] / count[valid] - cost*(dx*dx+dy*dy)
            # Streaming softmax with a shared running maximum per cell.
            peak = np.maximum(best[valid], score)
            old = np.exp(best[valid]-peak)
            weight = np.exp(score-peak)
            diff = _shift(b, dx, dy)[:, valid] - b[:, valid]
            delta[:, valid] = old*delta[:, valid] + weight*diff
            mass[valid] = old*mass[valid] + weight
            best[valid] = peak
    peak_weight = np.divide(1., mass, out=np.zeros_like(mass), where=mass > 0)
    # Matching samples already equal to the target need no interpolation.
    delta[:, np.all(a == b, axis=0)] = 0
    return b + delta*(m*peak_weight), peak_weight


def match_material(features, donor, receiver, *, strength, mean_gain,
                   spread_bounds, floor):
    """Transfer bounded channel statistics while preserving each vector norm.

    Use disjoint reference and target regions in one feature map. Returns
    updated features. Zero or degenerate vectors keep their input values.
    """
    a = _features(features)
    src, dst = (_weights(mask, a.shape[1:]) for mask in (donor, receiver))
    if not src.any() or not dst.any() or np.any((src > 0) & (dst > 0)):
        raise ValueError("Use nonempty disjoint donor and receiver weights")
    gain = _scalar(strength)
    blend = _scalar(mean_gain)
    bounds = _real(spread_bounds)
    if (gain > 1 or blend > 1 or bounds.shape != (2,)
            or not 0 < bounds[0] <= 1 <= bounds[1]):
        raise ValueError("Use gains in [0, 1] and positive bounds bracketing 1")
    eps = _scalar(floor, positive=True)

    def moments(m):
        weights = m / m.sum()
        center = np.sum(a*weights, axis=(1, 2), keepdims=True)
        spread = np.sqrt(np.sum((a-center)**2*weights, axis=(1, 2), keepdims=True))
        return center, np.hypot(spread, eps)

    ma, sa = moments(src)
    mb, sb = moments(dst)
    ratio = (sa/sb).clip(*bounds)
    direction = blend*(ma-mb) + (a-mb)*(ratio-1)
    updated = a + gain*dst*direction
    original = np.linalg.norm(a, axis=0)
    size = np.linalg.norm(updated, axis=0)
    valid = (dst > 0) & (original > eps) & (size > eps)
    result = a.copy()
    result[:, valid] = updated[:, valid] * (original[valid]/size[valid])
    return result


def contact_tone(reference, estimate, surface, receiver, *, offset, radius,
                 floor, contrast, strength):
    """Return an additive tone correction and gate on the receiving surface.

    Use a representative boolean surface sample. A shifted neighborhood
    of dissimilar reference features supplies proximity to a contact edge.
    Positive (dx, dy) shifts this influence right and down.
    """
    a, b = _features(reference), _features(estimate)
    if a.shape != b.shape:
        raise ValueError("Use matching reference and estimate shapes")
    zone = np.asarray(surface)
    if zone.shape != a.shape[1:] or zone.dtype.kind != "b" or not zone.any():
        raise ValueError("Use a nonempty boolean reference patch")
    m = _weights(receiver, a.shape[1:])
    if (np.shape(offset) != (2,) or any(type(v) is not int for v in offset)
            or type(radius) is not int or radius < 0):
        raise ValueError("Use an integer offset pair and nonnegative integer radius")
    eps = _scalar(floor, positive=True)
    threshold = _scalar(contrast, positive=True)
    gain = _scalar(strength)
    if gain > 1:
        raise ValueError("Strength must lie in [0, 1]")
    ref = _mean(a, 1)
    center = np.median(ref[:, zone], axis=1)
    other = np.median(_mean(b, 1)[:, zone], axis=1)
    distance = np.mean((ref-center[:, None, None])**2, axis=0)
    baseline = max(float(np.median(distance[zone])), eps)
    ratio = distance / baseline
    occupied = (ratio / (ratio + threshold))**2
    surface_like = 1 / (1 + (ratio / threshold)**2)
    nearby = _mean(occupied[None], min(radius, max(zone.shape)))[0]
    dx, dy = offset
    gate = m * surface_like * np.clip(_shift(nearby, -dx, -dy), 0, 1)
    return gain * (center-other)[:, None, None] * gate, gate
