"""Spatial support for region selection, smooth features and local review."""
import numpy as np

from .bands import _average, _positive, _region
from .flight import _features, _mask, _real


def rounded_regions(shape, bounds, radii, *, margin, shadow=None, protected=None):
    """Label reliable background (0), face (1) and optional shadow (2).

    Bounds are left, top, right, bottom in pixel-center coordinates. Radii
    run clockwise from top left. A shadow is a translated copy underneath,
    specified by (dx, dy). Protected sites and uncertain edges receive -1.
    """
    dims = np.asarray(shape)
    if dims.shape != (2,) or dims.dtype.kind not in "iu" or dims.min() < 1:
        raise ValueError("Use positive integer height and width")
    h, w = map(int, dims)
    box, r, gap = _real(bounds), _real(radii), _real(margin)
    if box.shape != (4,) or r.shape != (4,) or gap.ndim or gap < 0:
        raise ValueError("Supply four bounds, four radii and a nonnegative margin")
    left, top, right, bottom = box
    hx, hy = (right-left)/2, (bottom-top)/2
    if min(hx, hy) <= 0 or r.min() < 0 or r.max() > min(hx, hy):
        raise ValueError("Check rectangle dimensions and corner radii")
    y, x = np.ogrid[:h, :w]

    def distance(dx, dy):
        u, v = x-left-hx-dx, y-top-hy-dy
        radius = np.where(v < 0, np.where(u < 0, r[0], r[1]),
                          np.where(u < 0, r[3], r[2]))
        a, b = np.abs(u)-hx+radius, np.abs(v)-hy+radius
        outside = np.hypot(np.maximum(a, 0), np.maximum(b, 0))
        return outside + np.minimum(np.maximum(a, b), 0) - radius

    face = distance(0, 0)
    labels = np.full((h, w), -1, dtype=np.int8)
    labels[face < -gap] = 1
    clear = face > gap
    if shadow is not None:
        offset = _real(shadow)
        if offset.shape != (2,):
            raise ValueError("Use a single xy shadow offset")
        shade = distance(*offset)
        labels[clear & (shade < -gap)] = 2
        clear &= shade > gap
    labels[clear] = 0
    labels[_mask(protected, (h, w))] = -1
    return labels


def smooth_modes(features, region, *, count, radius, ridge):
    """Fit channel directions with high spatially averaged energy.

    Return (rows, scores, center). Rows map centered C x H x W features
    to the requested modes. Scores are descending ratios of smoothed
    energy to ridge-regularized original energy, using the same weights.
    """
    a = _features(features)
    m = _region(region, a.shape[1:])
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Use a positive integer count")
    if count > len(a) or np.count_nonzero(m) <= count:
        raise ValueError("Insufficient channels or supported locations")
    penalty = _positive(ridge)
    m = m/m.max()
    valid = m > 0
    w = m[valid]/m.sum()
    values = a[:, valid]
    offset = values-values[:, :1]
    shift = offset@w
    center = values[:, 0]+shift
    centered = offset-shift[:, None]
    field = np.zeros_like(a)
    field[:, valid] = centered
    smooth = _average(m, radius)(field)[:, valid]
    cov = (centered*w)@centered.T + penalty*np.eye(len(a))
    factor = np.linalg.cholesky(cov)
    whitened = np.linalg.solve(factor, smooth*np.sqrt(w))
    spectrum, vectors = np.linalg.eigh(whitened@whitened.T)
    scores = spectrum[::-1][:count]
    if scores[-1] <= np.finfo(float).eps*len(a)*max(1., scores[0]):
        raise ValueError("Too few supported smooth directions")
    rows = np.linalg.solve(factor.T, vectors[:, ::-1][:, :count]).T
    # Fix signs for isolated modes. Tied eigenspaces can still rotate.
    pivots = np.argmax(np.abs(rows), axis=1)
    rows *= np.sign(rows[np.arange(count), pivots])[:, None]
    return rows, scores, center


def region_peaks(reference, observed, masks):
    """Return mean error, peak error, peak xy and cell count for each mask.

    Error at each site is mean absolute difference over channels. Supply
    K nonempty boolean H x W masks. Ties select the first site in row order.
    """
    a, b = _features(reference), _features(observed)
    m = np.asarray(masks)
    if a.shape != b.shape or m.dtype.kind != "b" or m.ndim != 3 or m.shape[1:] != a.shape[1:]:
        raise ValueError("Use matching features and K x H x W boolean masks")
    counts = m.sum(axis=(1, 2))
    if not len(counts) or not counts.all():
        raise ValueError("Supply at least one mask with support in every region")
    error = np.abs(a-b).mean(axis=0)
    means, peaks, locations = [], [], []
    for region in m:
        indices = np.flatnonzero(region)
        values = error.ravel()[indices]
        index = np.argmax(values)
        y, x = divmod(indices[index], error.shape[1])
        means.append(values.mean())
        peaks.append(values[index])
        locations.append((x, y))
    return np.asarray(means), np.asarray(peaks), np.asarray(locations), counts

