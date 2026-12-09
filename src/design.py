"""Assemble the design matrix for a train/test pair, using training-only vocabulary."""

from __future__ import annotations

import pandas as pd

from src.data_ieee import FEATURE_ALLOWLIST
from src.modeling import fit_vocabulary, split_columns, to_matrix


def design_matrix(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Return (train_matrix, test_matrix, numeric_columns, categorical_columns)."""
    available = [column for column in FEATURE_ALLOWLIST if column in train.columns]
    numeric, categorical = split_columns(available)
    vocabulary = fit_vocabulary(train, categorical)
    return (
        to_matrix(train, numeric, categorical, vocabulary),
        to_matrix(test, numeric, categorical, vocabulary),
        numeric,
        categorical,
    )
