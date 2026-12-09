"""Metric harness: discrimination, operating point, uncertainty, and money.

Each test names the production change that would make it fail.
"""

import numpy as np
import pytest

from src.metrics import (
    bootstrap_ci,
    expected_cost,
    optimal_threshold,
    pr_auc,
    recall_at_fpr,
)


def separated(n_neg: int = 100, n_pos: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Negatives score below positives: the easiest case a metric can get."""
    y_true = np.array([0] * n_neg + [1] * n_pos)
    scores = np.array(
        [0.1 + i * 0.001 for i in range(n_neg)] + [0.9 + i * 0.001 for i in range(n_pos)]
    )
    return y_true, scores


def test_pr_auc_is_one_when_classes_are_perfectly_separated():
    y_true, scores = separated()

    assert pr_auc(y_true, scores) == pytest.approx(1.0)


def test_pr_auc_approaches_fraud_rate_when_scores_carry_no_information():
    y_true, _ = separated(n_neg=90, n_pos=10)
    constant = np.full(len(y_true), 0.5)

    # A constant scorer ranks randomly, so PR-AUC falls to the positive rate (0.1).
    assert pr_auc(y_true, constant) == pytest.approx(0.1, abs=0.02)


def test_recall_at_fpr_is_one_when_no_negative_scores_above_positives():
    y_true, scores = separated()

    assert recall_at_fpr(y_true, scores, max_fpr=0.01) == pytest.approx(1.0)


def test_recall_at_fpr_is_zero_when_every_negative_outranks_every_positive():
    y_true = np.array([0] * 100 + [1] * 10)
    scores = np.array([0.9] * 100 + [0.1] * 10)

    assert recall_at_fpr(y_true, scores, max_fpr=0.01) == pytest.approx(0.0)


def test_recall_at_fpr_never_increases_as_the_budget_shrinks():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    scores = rng.random(500)

    generous = recall_at_fpr(y_true, scores, max_fpr=0.10)
    tight = recall_at_fpr(y_true, scores, max_fpr=0.01)

    assert tight <= generous


def test_bootstrap_ci_brackets_the_point_estimate():
    y_true, scores = separated()

    low, high = bootstrap_ci(y_true, scores, pr_auc, n_boot=200, seed=42)

    assert low <= pr_auc(y_true, scores) <= high


def test_bootstrap_ci_is_reproducible_for_a_fixed_seed():
    y_true, scores = separated()

    first = bootstrap_ci(y_true, scores, pr_auc, n_boot=100, seed=42)
    second = bootstrap_ci(y_true, scores, pr_auc, n_boot=100, seed=42)

    assert first == second


def test_expected_cost_counts_missed_fraud_and_false_alarms():
    y_true = np.array([1, 0])
    scores = np.array([0.1, 0.9])

    # One fraud missed (20) and one legitimate transaction blocked (1).
    cost = expected_cost(y_true, scores, threshold=0.5, cost_fp=1.0, cost_fn=20.0)

    assert cost == pytest.approx(21.0)


def test_expected_cost_is_zero_for_a_perfect_ranking():
    y_true, scores = separated()

    cost = expected_cost(y_true, scores, threshold=0.5, cost_fp=1.0, cost_fn=20.0)

    assert cost == pytest.approx(0.0)


def test_metrics_reject_a_single_class_target():
    with pytest.raises(ValueError, match="both classes"):
        pr_auc(np.zeros(10), np.random.default_rng(1).random(10))


def brute_force_recall_at_fpr(y_true, scores, max_fpr):
    """Oracle: max recall over every distinct threshold whose FPR fits the budget."""
    labels = np.asarray(y_true)
    values = np.asarray(scores)
    positives = labels.sum()
    negatives = len(labels) - positives
    best = 0.0
    for threshold in np.unique(values):
        blocked = values >= threshold
        false_positives = int((blocked & (labels == 0)).sum())
        if false_positives / negatives <= max_fpr:
            best = max(best, int((blocked & (labels == 1)).sum()) / positives)
    return best


def test_recall_at_fpr_matches_brute_force_when_scores_tie():
    rng = np.random.default_rng(11)
    y_true = rng.integers(0, 2, size=200)
    scores = np.round(rng.random(200), 1)  # heavy ties, many collinear ROC vertices

    for budget in (0.01, 0.05, 0.2, 0.5):
        assert recall_at_fpr(y_true, scores, max_fpr=budget) == pytest.approx(
            brute_force_recall_at_fpr(y_true, scores, budget)
        )


def test_optimal_threshold_searches_beyond_a_fixed_grid():
    # Every score sits above 0.95, so a 0.05-step grid capped at 0.95 blocks the
    # whole book and reports a cost the data never forced.
    y_true = np.array([0] * 100 + [1] * 10)
    scores = np.array([0.99] * 100 + [0.999] * 10)

    threshold, cost = optimal_threshold(y_true, scores, cost_fp=1.0, cost_fn=20.0)

    assert cost == pytest.approx(0.0)
    assert threshold > 0.95


def test_bootstrap_ci_is_wide_for_a_noisy_scorer():
    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 2, size=400)
    scores = rng.random(400)

    low, high = bootstrap_ci(y_true, scores, pr_auc, n_boot=200, seed=42)

    assert low < pr_auc(y_true, scores) < high
    assert low < high


def test_bootstrap_ci_changes_when_the_seed_changes():
    rng = np.random.default_rng(5)
    y_true = rng.integers(0, 2, size=400)
    scores = rng.random(400)

    assert bootstrap_ci(y_true, scores, pr_auc, n_boot=100, seed=42) != bootstrap_ci(
        y_true, scores, pr_auc, n_boot=100, seed=43
    )


def test_recall_at_fpr_keeps_roc_vertices_inside_the_budget():
    # `roc_curve` drops "suboptimal" vertices by default. Here the only point whose
    # FPR fits a 70.6% budget is one of them: the honest answer is 1/3, the dropped
    # curve answers 0.0. Small evaluation windows hit this constantly.
    y_true = np.array([0, 0, 1, 0, 1, 0, 1])
    scores = np.array([0.9, 0.8, 0.8, 0.7, 0.7, 0.6, 0.6])

    assert recall_at_fpr(y_true, scores, max_fpr=0.70588) == pytest.approx(1 / 3)
