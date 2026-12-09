"""Turn a mixed transaction frame into a numeric matrix both models can consume.

Categorical columns are encoded from the *training* vocabulary only; anything the
model has not seen becomes -1, so a new merchant appears as "unknown" rather than
silently reusing someone else's code.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

CATEGORICAL_COLUMNS = (
    "ProductCD",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
)

UNKNOWN = -1


def split_columns(columns: Sequence[str]) -> tuple[list[str], list[str]]:
    """Separate categorical from numeric, preserving order and dropping unknown kinds."""
    categorical = [column for column in columns if column in CATEGORICAL_COLUMNS]
    numeric = [column for column in columns if column not in CATEGORICAL_COLUMNS]
    return numeric, categorical


def fit_vocabulary(
    train: pd.DataFrame, categorical: Sequence[str]
) -> dict[str, dict[object, int]]:
    """Map each category to an integer using the training rows only."""
    vocabulary: dict[str, dict[object, int]] = {}
    for column in categorical:
        values = train[column].astype("object").where(train[column].notna(), "__missing__")
        uniques = values.unique()
        vocabulary[column] = {value: index for index, value in enumerate(uniques)}
    return vocabulary


def to_matrix(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    categorical: Sequence[str],
    vocabulary: dict[str, dict[object, int]],
) -> pd.DataFrame:
    """Numeric float32 matrix. Unseen categories become -1; missing numbers stay NaN."""
    columns: dict[str, pd.Series | np.ndarray] = {}

    for column in numeric:
        columns[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in categorical:
        values = frame[column].astype("object").where(frame[column].notna(), "__missing__")
        columns[column] = values.map(vocabulary[column]).fillna(UNKNOWN)

    matrix = pd.DataFrame(columns, index=frame.index)
    return matrix.astype("float32")
