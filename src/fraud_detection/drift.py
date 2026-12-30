"""Detect that live payments no longer look like the data behind the model.

True fraud labels arrive weeks later, when customers complain. Drift in the inputs
and in the scores can be seen at once, so it is the early warning.

The measure is the population stability index (PSI). It cuts a feature into bins and
compares the share of rows per bin: ``sum((new - old) * ln(new / old))``.
"""

import json
from collections import deque
from pathlib import Path
from typing import Any, Self

import numpy as np

from fraud_detection.config import (
    DRIFT_WINDOW,
    MAX_DRIFTED_SHARE,
    MIN_DRIFT_ROWS,
    N_BINS,
    PSI_ALERT,
    PSI_WATCH,
)

SCORE = "model_score"
SMALLEST_SHARE = 1e-4  # an empty bin would mean dividing by zero


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return the share of rows in each bin. Missing values are the last bin."""
    missing = np.isnan(values)
    bins = np.searchsorted(edges, values[~missing], side="right")
    counts = np.append(np.bincount(bins, minlength=len(edges) + 1), missing.sum())
    return counts / len(values)


def psi(old: np.ndarray, new: np.ndarray) -> float:
    """Return the population stability index of two lists of bin shares."""
    old = np.maximum(old, SMALLEST_SHARE)
    new = np.maximum(new, SMALLEST_SHARE)
    return float(np.sum((new - old) * np.log(new / old)))


class DriftReference:
    """The normal distribution of each feature and of the score."""

    def __init__(self, profiles: dict[str, dict[str, list[float]]]) -> None:
        self.profiles = profiles

    @classmethod
    def fit(cls, names: list[str], values: np.ndarray, scores: np.ndarray) -> Self:
        """Save the bin edges (quantiles) and the share of rows in each bin."""
        profiles = {}
        columns = [*values.T, scores]
        for name, raw in zip([*names, SCORE], columns, strict=True):
            column = np.asarray(raw, dtype=float)
            known = column[~np.isnan(column)]
            inner = np.linspace(0, 1, N_BINS + 1)[1:-1]
            edges = np.unique(np.quantile(known, inner)) if len(known) else np.array([])
            shares = bin_shares(column, edges)
            profiles[name] = {"edges": edges.tolist(), "shares": shares.tolist()}
        return cls(profiles)

    def report(self, values: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
        """Compare new rows with the reference and give an overall status."""
        result = {}
        columns = [*values.T, scores]
        for (name, profile), raw in zip(self.profiles.items(), columns, strict=True):
            edges = np.asarray(profile["edges"])
            new = bin_shares(np.asarray(raw, dtype=float), edges)
            result[name] = psi(np.asarray(profile["shares"]), new)
        score_psi = result.pop(SCORE)
        drifted = {name: v for name, v in result.items() if v > PSI_ALERT}
        drifted_share = len(drifted) / len(result)
        if score_psi > PSI_ALERT or drifted_share > MAX_DRIFTED_SHARE:
            status = "retrain"
        elif score_psi > PSI_WATCH or drifted:
            status = "watch"
        else:
            status = "stable"
        largest = sorted(drifted.items(), key=lambda item: -item[1])[:10]
        return {
            "status": status,
            "rows": len(scores),
            "score_psi": round(score_psi, 4),
            "drifted_share": round(drifted_share, 4),
            "largest_drift": {name: round(value, 4) for name, value in largest},
        }

    def save(self, path: Path) -> None:
        """Write the reference as JSON. It holds shares only, no payments."""
        path.write_text(json.dumps(self.profiles) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a reference that ``save`` wrote."""
        return cls(json.loads(path.read_text()))


class DriftMonitor:
    """Keep the latest live payments and compare them with the reference."""

    def __init__(self, reference: DriftReference, window: int = DRIFT_WINDOW) -> None:
        self.reference = reference
        self._rows: deque[tuple[np.ndarray, float]] = deque(maxlen=window)

    def add(self, values: np.ndarray, score: float) -> None:
        """Remember one scored payment. The oldest one is dropped when full."""
        self._rows.append((values, score))

    def report(self) -> dict[str, Any]:
        """Return the drift report, or say that there are too few payments."""
        if len(self._rows) < MIN_DRIFT_ROWS:
            return {"status": "collecting", "rows": len(self._rows)}
        values, scores = zip(*self._rows, strict=True)
        return self.reference.report(np.vstack(values), np.asarray(scores))
