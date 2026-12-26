"""Fit nonnegative fusion weights from explicit local feedback, offline."""

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from api.search import DEFAULT_WEIGHTS

log = logging.getLogger(__name__)
MIN_RATINGS = 3


def read_entries(folder: Path, *, newest_first: bool = False) -> Iterator[dict]:
    """Read valid feedback objects in stable order, optionally by modification time."""
    paths = sorted(folder.glob("*.json"))
    if newest_first:
        paths.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in paths:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("Skipping unreadable feedback %s: %s", path.name, exc)
            continue
        if isinstance(entry, dict):
            yield entry


def training_rows(entries):
    names = list(DEFAULT_WEIGHTS)
    for item in entries:
        if not isinstance(item, dict) or item.get("rating") not in (0, 1, 2):
            continue
        comparison = item.get("comparison")
        if not isinstance(comparison, dict) or comparison.get("mode") != "shape":
            continue
        components = comparison.get("components")
        if not isinstance(components, dict) or not all(n in components for n in names):
            continue
        row = [components[n] for n in names]
        if all(isinstance(v, (int, float)) and -1 <= v <= 1 for v in row):
            yield row, int(item["rating"] > 0)


def fit(entries):
    return fit_rows(list(training_rows(entries)))


def fit_rows(rows):
    names = list(DEFAULT_WEIGHTS)
    y = [label for _, label in rows]
    if min(y.count(1), y.count(0)) < MIN_RATINGS:
        raise ValueError("Need at least 3 positive and 3 negative fused shape ratings")
    X = np.asarray([row for row, _ in rows])
    y = np.asarray(y)
    prior = np.array(list(DEFAULT_WEIGHTS.values()), dtype=float)

    def loss(theta):
        w, b = theta[:-1], theta[-1]
        logits = X @ w + b
        return np.sum(np.logaddexp(0, logits) - y * logits) + 0.05 * np.sum((w - prior) ** 2)

    result = minimize(loss, np.r_[prior, -3.0], bounds=[(0.05, 20)] * len(names) + [(None, None)])
    if not result.success:
        raise ValueError(result.message)
    return dict(zip(names, result.x[:-1].tolist(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    weights = fit(read_entries(args.root / "feedback"))
    out = args.root / "index" / "weights.json"
    out.write_text(json.dumps(weights, indent=2))
    print("Saved", out, "Restart the API to activate.")
