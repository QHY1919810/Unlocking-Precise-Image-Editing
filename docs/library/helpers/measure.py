"""Measure an edited image against its source without writing either one.

Portable adaptations of PIECE paint_0046 (color position, footprint and grid)
and chart_0003 (protected margins). The outputs are local diagnostics.
"""
import argparse
import json

import numpy as np
from PIL import Image


def read_rgb(path):
    """Read a single, opaque raster in stored orientation."""
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("Use single-frame images")
        if im.getexif().get(274, 1) != 1:
            raise ValueError("Apply EXIF orientation first")
        if "A" in im.getbands() or im.info.get("transparency") is not None:
            if im.convert("RGBA").getchannel("A").getextrema() != (255, 255):
                raise ValueError("Flatten both images against the same background first")
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def outline(mask):
    """Inner 4-neighbor boundary, with the area outside the image set to False."""
    p = np.pad(mask, 1)
    return mask & ~(p[1:-1, :-2] & p[1:-1, 2:] & p[:-2, 1:-1] & p[2:, 1:-1])


def shape(mask):
    y, x = np.nonzero(mask)
    if x.size == 0:
        return dict(pixels=0, centroid_xy=None, box_xyxy=None, edge_pixels=0)
    return dict(pixels=int(x.size), centroid_xy=[float(x.mean()), float(y.mean())],
                box_xyxy=[int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)],
                edge_pixels=int(outline(mask).sum()))


def measure(source, edited, *, color=None, tolerance=30, region=None,
            expected=None, change=5, grid=4):
    """Accept two H × W × 3 uint8 arrays. Boxes use exclusive upper bounds."""
    src, dst = np.asarray(source), np.asarray(edited)
    if src.shape != dst.shape or src.ndim != 3 or src.shape[-1] != 3:
        raise ValueError("Use two aligned RGB images of the same size")
    h, w, _ = src.shape
    if min(h, w) < 1 or not 1 <= grid <= 32:
        raise ValueError("Use nonempty arrays and a grid from 1 to 32")
    for a in (src, dst):
        if not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() > 255:
            raise ValueError("Expected integer channel values in [0, 255]")
    src, dst = src.astype(np.int16, copy=False), dst.astype(np.int16, copy=False)
    if not (0 <= change <= 255 and 0 <= tolerance <= 255):
        raise ValueError("Use thresholds in [0, 255]")
    delta = np.abs(src - dst)
    changed = delta.max(2) > change
    rows = min(h, w, grid)
    result = dict(size_wh=[w, h], change_threshold=change, changed_pixels=int(changed.sum()),
                  changed_grid=[[int(x.sum()) for x in np.array_split(row, rows, axis=1)]
                                for row in np.array_split(changed, rows, axis=0)])
    if region is not None:
        x0, y0, x1, y1 = region
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Keep the editable box inside the image with positive area")
        outside = np.ones((h, w), bool)
        outside[y0:y1, x0:x1] = False
        result["protected"] = dict(editable_xyxy=list(region), pixels=int(outside.sum()),
                                   changed_pixels=int(changed[outside].sum()),
                                   rgb_mae=float(delta[outside].mean()) if outside.any() else None)
    if color is not None:
        c = np.asarray(color)
        if c.shape != (3,) or not np.issubdtype(c.dtype, np.integer) or c.min() < 0 or c.max() > 255:
            raise ValueError("Supply one RGB triplet in [0, 255]")
        c = c.astype(np.int16)
        a, b = [np.abs(x-c).max(2) <= tolerance for x in (src, dst)]
        one, two = shape(a), shape(b)
        vector = None
        if one["pixels"] and two["pixels"]:
            vector = [j-i for i, j in zip(one["centroid_xy"], two["centroid_xy"])]
        target = dict(color_rgb=c.tolist(), tolerance=tolerance, source=one, edited=two,
                      old_footprint_overlap_px=int((a & b).sum()), shift_xy=vector)
        if expected is not None:
            if np.shape(expected) != (2,) or not np.isfinite(expected).all():
                raise ValueError("Use two finite displacement values")
            target["expected_xy"] = list(expected)
            target["error_xy"] = [i-j for i, j in zip(vector, expected)] if vector else None
        result["target"] = target
    elif expected is not None:
        raise ValueError("Specify --color when measuring displacement")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("edited")
    p.add_argument("--color", nargs=3, type=int, metavar=("R", "G", "B"))
    p.add_argument("--tolerance", type=int, default=30, help="maximum per-channel RGB distance")
    p.add_argument("--region", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                   help="editable box. All pixels outside it are protected")
    p.add_argument("--expected", nargs=2, type=float, metavar=("DX", "DY"))
    p.add_argument("--change", type=int, default=5, help="strict per-channel change threshold")
    p.add_argument("--grid", type=int, default=4, help="cells per axis, capped at the smaller side")
    args = vars(p.parse_args())
    try:
        src, dst = read_rgb(args.pop("source")), read_rgb(args.pop("edited"))
        print(json.dumps(measure(src, dst, **args), indent=2, allow_nan=False))
    except (OSError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
