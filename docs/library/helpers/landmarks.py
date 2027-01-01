"""Read-only landmark and texture checks for registered image pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .measure import read_rgb
else:
    from measure import read_rgb


def _coords(value, length):
    if (not isinstance(value, (tuple, list)) or len(value) != length
            or not all(type(n) is int for n in value)):
        raise ValueError(f"Expected {length} integer coordinates")
    return value


def _luma(rgb):
    return rgb @ np.array([.299, .587, .114])


def _detail(rgb):
    y = _luma(rgb)
    # Four-neighbour Laplacian on the interior, with no padding.
    return ((y[1:-1, 1:-1] - y[:-2, 1:-1]) + (y[1:-1, 1:-1] - y[2:, 1:-1])
            + (y[1:-1, 1:-1] - y[1:-1, :-2]) + (y[1:-1, 1:-1] - y[1:-1, 2:]))


def _compare_region(a, b, x0, y0):
    delta = np.abs(b.astype(np.int16) - a.astype(np.int16))
    peak = int(delta.max())
    y, x = np.unravel_index(delta.max(axis=2).argmax(), delta.shape[:2])
    p, q = _detail(a), _detail(b)
    pn = float(np.sqrt(np.sum(p * p)))
    qn = float(np.sqrt(np.sum(q * q)))
    return {
        "mae": float(delta.mean()),
        "max_channel_change": peak,
        "strongest_delta_at": [x0 + int(x), y0 + int(y)] if peak else None,
        "detail_amplitude_ratio": qn / pn if pn else None,
        "signed_detail_alignment": (float(np.clip(np.sum(p * q) / (pn * qn), -1, 1))
                                    if pn and qn else None),
    }


def inspect(before, after, spec):
    """Compare integer RGB arrays in [0, 255] using current-image landmarks."""
    if (before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3
            or not before.size):
        raise ValueError("Use two nonempty, aligned RGB images of the same size")
    for image in (before, after):
        if image.dtype.kind not in "iu" or image.min() < 0 or image.max() > 255:
            raise ValueError("Expected integer RGB in the range 0 to 255")
    h, w = before.shape[:2]
    groups = ("points", "eyes", "protected")
    if not isinstance(spec, dict) or set(spec) - {"size", *groups}:
        raise ValueError("Use size, points, eyes and protected fields")
    if tuple(_coords(spec.get("size"), 2)) != (w, h):
        raise ValueError("Measure landmarks on this canvas")
    if not all(isinstance(spec.get(k, {}), dict) for k in groups) or not any(
            spec.get(k) for k in groups):
        raise ValueError("Specify at least one named point, eye or region")

    def sample(point):
        x, y = _coords(point, 2)
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Point outside the canvas")
        a, b = before[y, x], after[y, x]
        return {"rgb_in": a.tolist(), "rgb_out": b.tolist(),
                "Y_in": float(_luma(a)), "Y_out": float(_luma(b)),
                "max_channel_change": int(np.abs(b.astype(np.int16) - a.astype(np.int16)).max())}

    result = {k: {} for k in groups}
    for name, point in spec.get("points", {}).items():
        result["points"][name] = sample(point)
    for name, eye in spec.get("eyes", {}).items():
        if (not isinstance(eye, dict) or set(eye) != {"glint", "pupil", "sclera", "iris"}
                or not isinstance(eye["iris"], list) or not eye["iris"]):
            raise ValueError("Each eye needs glint, pupil, sclera and a nonempty iris list")
        data = {key: sample(eye[key]) for key in ("glint", "pupil", "sclera")}
        data["iris_samples"] = [sample(point) for point in eye["iris"]]
        for label in ("in", "out"):
            key = "Y_" + label
            pupil = data["pupil"][key]
            iris = float(np.median([s[key] for s in data["iris_samples"]]))
            data["glint_pupil_gap_" + label] = data["glint"][key] - pupil
            data["iris_pupil_gap_" + label] = iris - pupil
        result["eyes"][name] = data
    for name, box in spec.get("protected", {}).items():
        x0, y0, x1, y1 = _coords(box, 4)
        if not (0 <= x0 <= x1 - 3 and x1 <= w and 0 <= y0 <= y1 - 3 and y1 <= h):
            raise ValueError("Keep each box inside the canvas and at least 3 by 3")
        result["protected"][name] = _compare_region(
            before[y0:y1, x0:x1], after[y0:y1, x0:x1], x0, y0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("edited")
    parser.add_argument("landmarks", type=Path)
    args = parser.parse_args()
    try:
        spec = json.loads(args.landmarks.read_bytes())
        report = inspect(read_rgb(args.source), read_rgb(args.edited), spec)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

