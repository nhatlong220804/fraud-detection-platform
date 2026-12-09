"""Dataset contract and chronological split.

The scoring service must never see the future: every split here is time-ordered,
so a model trained on one window is evaluated on what actually came after it.
"""

from pathlib import Path

import pandas as pd

V_COLUMNS = tuple(f"V{i}" for i in range(1, 29))
REQUIRED_COLUMNS: tuple[str, ...] = ("Time", *V_COLUMNS, "Amount", "Class")


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Read the transaction CSV, validate the contract, and order it by time."""
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    return frame.sort_values("Time", kind="mergesort").reset_index(drop=True)


def count_cross_split_duplicates(*parts: pd.DataFrame) -> int:
    """Number of distinct rows that appear in more than one split.

    A duplicated row on both sides of a split is leakage: the model is scored on
    something it already memorised. Whole-row equality is the strict check; a real
    bank would compare on a transaction key instead.
    """
    tagged = pd.concat(
        [part.assign(_split=index) for index, part in enumerate(parts)],
        ignore_index=True,
    )
    row_columns = [column for column in tagged.columns if column not in ("_split", "Class")]
    splits_per_row = tagged.groupby(row_columns, dropna=False)["_split"].nunique()
    return int((splits_per_row > 1).sum())


def time_split(
    frame: pd.DataFrame,
    train_frac: float = 0.7,
    valid_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically into train / valid / test with no shared rows."""
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")
    if not 0 < valid_frac < 1 - train_frac:
        raise ValueError("valid_frac must leave room for a test split")

    ordered = frame.sort_values("Time", kind="mergesort")
    total = len(ordered)
    train_end = int(total * train_frac)
    valid_end = train_end + int(total * valid_frac)

    return (
        ordered.iloc[:train_end],
        ordered.iloc[train_end:valid_end],
        ordered.iloc[valid_end:],
    )
