"""Metrics that match how fraud decisions are actually made.

Accuracy is useless at a 0.17% fraud rate. What matters is:
discrimination (PR-AUC), the operating point the business can afford
(recall at a fixed false-positive budget), uncertainty (bootstrap CI),
and the money the chosen threshold loses.
"""

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score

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
    """Recall achievable while flagging at most `max_fpr` of legitimate transactions.

    Computed from all distinct thresholds directly. `sklearn.roc_curve` drops
    "suboptimal" vertices by default, which can silently remove the only vertex that
    fits the budget on small evaluation windows.
    """
    labels = _as_both_classes(y_true)
    predictions = np.asarray(scores)
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be in [0, 1]")

    order = np.argsort(-predictions, kind="mergesort")
    ranked = labels[order]
    positives = int(labels.sum())
    negatives = labels.size - positives

    true_positives = np.cumsum(ranked == 1)
    false_positives = np.cumsum(ranked == 0)
    # A threshold admits whole tie groups, not individual rows: keep the last row of
    # each distinct score so every candidate is a threshold a caller could set.
    group_ends = np.r_[np.where(np.diff(predictions[order]) != 0)[0], predictions.size - 1]

    true_positives = true_positives[group_ends]
    false_positives = false_positives[group_ends]
    within_budget = false_positives <= max_fpr * negatives
    if not within_budget.any():
        return 0.0
    return float(true_positives[within_budget].max() / positives)


def optimal_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    cost_fp: float = 1.0,
    cost_fn: float = 20.0,
) -> tuple[float, float]:
    """Threshold minimising `fp * cost_fp + fn * cost_fn` over every distinct score.

    Also considers "allow everything" (a threshold just above the highest score), which
    is optimal when false-positive cost dominates. Returns (threshold, total cost).
    """
    labels = _as_both_classes(y_true)
    predictions = np.asarray(scores)

    order = np.argsort(-predictions, kind="mergesort")
    ranked = labels[order]
    sorted_scores = predictions[order]

    true_positives = np.cumsum(ranked == 1)
    false_positives = np.cumsum(ranked == 0)
    group_ends = np.r_[np.where(np.diff(sorted_scores) != 0)[0], sorted_scores.size - 1]

    thresholds = sorted_scores[group_ends]
    fp = false_positives[group_ends]
    tp = true_positives[group_ends]
    fn = labels.sum() - tp
    costs = fp * cost_fp + fn * cost_fn

    allow_all_cost = float(labels.sum() * cost_fn)
    if allow_all_cost < costs.min():
        return float(np.nextafter(sorted_scores[0], np.inf)), allow_all_cost

    best = int(np.argmin(costs))
    return float(thresholds[best]), float(costs[best])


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
