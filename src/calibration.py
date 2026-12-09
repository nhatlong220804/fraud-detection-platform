"""Calibration: turn a ranking model into something whose 0.9 means 0.9.

Two methods, because they fail differently. Platt fits a logistic curve and is
stable with few positives; isotonic fits a monotone step function and overfits
when the calibration window is small.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

Method = Literal["platt", "isotonic"]
EPS = 1e-6


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def brier(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mean squared error of the probabilities. Lower is better, 0 is perfect."""
    return float(np.mean((np.asarray(scores) - np.asarray(y_true)) ** 2))


def fit_calibrator(scores: np.ndarray, y_true: np.ndarray, method: Method = "platt"):
    """Fit on a held-out window, never on the test window."""
    labels = np.asarray(y_true)
    if np.unique(labels).size < 2:
        raise ValueError("calibration needs both classes in the calibration window")

    if method == "platt":
        return LogisticRegression(C=1e6, solver="lbfgs").fit(_logit(scores), labels)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
            np.asarray(scores, dtype=float), labels
        )
    raise ValueError("method must be 'platt' or 'isotonic', got: " + str(method))


def apply_calibrator(calibrator, scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if isinstance(calibrator, LogisticRegression):
        return calibrator.predict_proba(_logit(values))[:, 1]
    return calibrator.predict(values)


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    """Weighted gap between predicted probability and observed fraud rate per bin."""
    labels = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(scores, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)

    error = 0.0
    for bucket in range(bins):
        mask = index == bucket
        if not mask.any():
            continue
        weight = mask.sum() / len(labels)
        error += weight * abs(probabilities[mask].mean() - labels[mask].mean())
    return float(error)


def reliability_table(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Per-bin counts and rates, ready to plot or paste into a report."""
    labels = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(scores, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)

    rows = []
    for bucket in range(bins):
        mask = index == bucket
        rows.append(
            {
                "bin_low": edges[bucket],
                "bin_high": edges[bucket + 1],
                "count": int(mask.sum()),
                "mean_score": float(probabilities[mask].mean()) if mask.any() else 0.0,
                "observed_rate": float(labels[mask].mean()) if mask.any() else 0.0,
            }
        )
    return pd.DataFrame(rows)
