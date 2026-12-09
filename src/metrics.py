"""Metrics that match how fraud decisions are actually made.

Accuracy is useless at a 0.17% fraud rate. What matters is:
discrimination (PR-AUC), the operating point the business can afford
(recall at a fixed false-positive budget), uncertainty (bootstrap CI),
and the money the chosen threshold loses.
"""

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

Metric = Callable[[np.ndarray, np.ndarray], float]


def _as_both_classes(y_true: np.ndarray) -> np.ndarray:
    labels = np.asarray(y_true)
    if np.unique(labels).size < 2:
        raise ValueError("y_true must contain both classes")
    return labels


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision)."""
    labels = _as_both_classes(y_true)
    return float(average_precision_score(labels, np.asarray(scores)))


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Recall achievable while flagging at most `max_fpr` of legitimate transactions."""
    labels = _as_both_classes(y_true)
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, np.asarray(scores))
    within_budget = false_positive_rate <= max_fpr
    return float(np.max(true_positive_rate[within_budget])) if within_budget.any() else 0.0


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: Metric,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a metric; deterministic for a fixed seed."""
    labels = _as_both_classes(y_true)
    predictions = np.asarray(scores)
    rng = np.random.default_rng(seed)
    size = labels.size

    estimates: list[float] = []
    for _ in range(n_boot):
        sample = rng.integers(0, size, size)
        if np.unique(labels[sample]).size < 2:
            continue
        estimates.append(metric(labels[sample], predictions[sample]))

    if not estimates:
        raise ValueError("no bootstrap sample contained both classes")

    return (
        float(np.quantile(estimates, alpha / 2)),
        float(np.quantile(estimates, 1 - alpha / 2)),
    )


def expected_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    cost_fp: float = 1.0,
    cost_fn: float = 20.0,
) -> float:
    """Money lost at a threshold: false alarms cost `cost_fp`, missed fraud `cost_fn`."""
    labels = np.asarray(y_true)
    blocked = (np.asarray(scores) >= threshold).astype(int)
    false_positives = int(((blocked == 1) & (labels == 0)).sum())
    false_negatives = int(((blocked == 0) & (labels == 1)).sum())
    return float(false_positives * cost_fp + false_negatives * cost_fn)
