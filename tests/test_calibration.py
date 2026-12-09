"""Calibration helpers: Platt, isotonic, Brier, ECE, reliability table."""

import numpy as np
import pytest

from src.calibration import (
    apply_calibrator,
    brier,
    expected_calibration_error,
    fit_calibrator,
    reliability_table,
)


def test_brier_is_zero_for_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 0.0, 1.0, 1.0])

    assert brier(y_true, scores) == pytest.approx(0.0)


def test_brier_counts_confident_mistakes_heavily():
    y_true = np.array([0, 0])
    confident_wrong = np.array([1.0, 1.0])

    assert brier(y_true, confident_wrong) == pytest.approx(1.0)


def test_platt_pulls_constant_overconfident_scores_to_the_base_rate():
    # The model says 0.9 for everything, but half the rows are fraud.
    y_true = np.array([0, 1] * 100)
    scores = np.full(200, 0.9)

    calibrator = fit_calibrator(scores, y_true, method="platt")
    calibrated = apply_calibrator(calibrator, scores)

    assert calibrated.mean() == pytest.approx(0.5, abs=0.05)


def test_isotonic_mapping_is_monotone():
    rng = np.random.default_rng(3)
    scores = rng.random(500)
    y_true = (rng.random(500) < scores).astype(int)

    calibrator = fit_calibrator(scores, y_true, method="isotonic")
    grid = np.linspace(0.0, 1.0, 50)
    calibrated = apply_calibrator(calibrator, grid)

    assert np.all(np.diff(calibrated) >= -1e-9)


def test_unknown_calibration_method_is_rejected():
    with pytest.raises(ValueError, match="platt"):
        fit_calibrator(np.array([0.1, 0.9]), np.array([0, 1]), method="magic")


def test_ece_is_zero_when_scores_match_observed_rates():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 0.0, 1.0, 1.0])

    assert expected_calibration_error(y_true, scores, bins=2) == pytest.approx(0.0)


def test_ece_grows_when_confidence_exceeds_hit_rate():
    y_true = np.zeros(100, dtype=int)
    scores = np.full(100, 0.9)

    assert expected_calibration_error(y_true, scores) == pytest.approx(0.9, abs=0.01)


def test_reliability_table_covers_every_row():
    rng = np.random.default_rng(7)
    scores = rng.random(300)
    y_true = (rng.random(300) < scores).astype(int)

    table = reliability_table(y_true, scores, bins=10)

    assert table["count"].sum() == 300
