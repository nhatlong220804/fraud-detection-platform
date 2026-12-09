"""A deliberately dumb baseline.

If a calibrated linear model cannot beat this, the features are the problem,
not the model family. Every stronger model has to justify itself against it.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import V_COLUMNS

FEATURE_COLUMNS: tuple[str, ...] = (*V_COLUMNS, "Amount")


def fit_baseline(
    train: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLUMNS,
    random_state: int = 42,
):
    """Fit an imbalance-aware logistic regression; the reference every model must beat."""
    if train.empty:
        raise ValueError("cannot fit on an empty training frame")

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(train[list(feature_cols)], train["Class"])
    return model


def predict_scores(
    model,
    frame: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLUMNS,
) -> np.ndarray:
    """Probability of fraud for each row."""
    return model.predict_proba(frame[list(feature_cols)])[:, 1]
