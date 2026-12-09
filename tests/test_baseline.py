"""Baseline model: probabilities, determinism, and refusing empty training data."""

import numpy as np
import pandas as pd
import pytest

from src.baseline import FEATURE_COLUMNS, fit_baseline, predict_scores
from src.data import REQUIRED_COLUMNS


def make_frame(rows: int = 80, frauds: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"Time": np.arange(rows)})
    for column in FEATURE_COLUMNS:
        frame[column] = rng.normal(size=rows)
    frame["Class"] = [0] * (rows - frauds) + [1] * frauds
    return frame[list(REQUIRED_COLUMNS)]


def test_predict_scores_returns_one_probability_per_row():
    frame = make_frame()
    model = fit_baseline(frame)

    scores = predict_scores(model, frame)

    assert scores.shape == (len(frame),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_fit_baseline_is_deterministic_for_a_fixed_seed():
    frame = make_frame()

    first = predict_scores(fit_baseline(frame, random_state=42), frame)
    second = predict_scores(fit_baseline(frame, random_state=42), frame)

    assert np.allclose(first, second)


def test_fit_baseline_rejects_an_empty_training_frame():
    empty = make_frame().iloc[0:0]

    with pytest.raises(ValueError, match="empty"):
        fit_baseline(empty)
