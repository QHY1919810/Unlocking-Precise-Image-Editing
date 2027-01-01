"""Check signed displacement of corresponding points in a registered image pair."""
import argparse
from collections.abc import Mapping
import json
from math import hypot, isfinite
from numbers import Real
from pathlib import Path


def _pair(value):
    if isinstance(value, (str, bytes, Mapping, set, frozenset)):
        raise ValueError("Expected an ordered pair of numbers")
    try:
        x, y = value
        if not all(isinstance(v, Real) and not isinstance(v, bool) for v in (x, y)):
            raise ValueError("Expected numeric coordinates")
        pair = float(x), float(y)
    except (TypeError, OverflowError) as exc:
        raise ValueError("Expected two finite coordinates") from exc
    if not all(map(isfinite, pair)):
        raise ValueError("Expected finite coordinates")
    return pair


def _difference(a, b):
    return _pair((a[0] - b[0], a[1] - b[1]))


def _measure(before, after, requested, stationary):
    if (not isinstance(before, Mapping) or not isinstance(after, Mapping)
            or not before or before.keys() != after.keys()
            or not all(isinstance(k, str) and k for k in before)):
        raise ValueError("Use the same nonempty landmark names in both images")
    if not isinstance(stationary, (list, tuple, set, frozenset)) or not all(
            isinstance(k, str) for k in stationary):
        raise ValueError("Specify stationary names as a collection")
    fixed = set(stationary)
    if not fixed <= before.keys() or len(fixed) != len(stationary):
        raise ValueError("Unknown or duplicate stationary name")
    if isinstance(requested, Mapping):
        if requested.keys() != before.keys() - fixed:
            raise ValueError("Supply a vector for each moving point only")
        vectors = {k: _pair(v) for k, v in requested.items()}
    else:
        common = _pair(requested)
        vectors = dict.fromkeys(before, common)
    rows = {}
    for name in before:
        observed = _difference(_pair(after[name]), _pair(before[name]))
        target = (0.0, 0.0) if name in fixed else vectors[name]
        residual = _difference(observed, target)
        error = hypot(*residual)
        if not isfinite(error):
            raise ValueError("Displacement magnitude out of range")
        rows[name] = dict(observed_xy=observed, expected_xy=target, error_xy=residual,
                          error_length=error, stationary=name in fixed)
    return rows


def displacement_errors(before, after, requested, stationary=()):
    """Return observed minus expected (dx, dy) for each named landmark."""
    return {k: row["error_xy"] for k, row in
            _measure(before, after, requested, stationary).items()}


def report(before, after, requested, stationary=()):
    """Return per-point residuals and independent summaries of motion and drift."""
    rows = _measure(before, after, requested, stationary)

    def summary(fixed):
        group = {k: r["error_length"] for k, r in rows.items() if r["stationary"] == fixed}
        if not group:
            return None
        largest = max(group.values())
        return dict(count=len(group), max_error=largest,
                    worst_points=[k for k, value in group.items() if largest > 0 and value == largest])

    return dict(points=rows, moving=summary(False), stationary=summary(True))


def _unique(items):
    results = {}
    for k, v in items:
        if k in results:
            raise ValueError(f"Duplicate JSON field {k!r}")
        results[k] = v
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    try:
        spec = json.loads(args.measurements.read_bytes(), object_pairs_hook=_unique)
        if not isinstance(spec, dict) or set(spec) - {"before", "after", "requested", "stationary"}:
            raise ValueError("Expected before, after, requested and optional stationary")
        data = report(spec["before"], spec["after"], spec["requested"], spec.get("stationary", []))
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

