"""Data contract and chronological split.

Each test names the production change that would make it fail.
"""

import pandas as pd
import pytest

from src.data import (
    REQUIRED_COLUMNS,
    count_cross_split_duplicates,
    load_transactions,
    time_split,
)

FEATURES = [c for c in REQUIRED_COLUMNS if c not in ("Time", "Class")]


def make_frame(n: int = 100, frauds: int = 5) -> pd.DataFrame:
    """Synthetic frame with unique, increasing timestamps."""
    frame = pd.DataFrame(
        {
            "Time": list(range(n)),
            **{c: [0.0] * n for c in FEATURES},
            "Class": [0] * (n - frauds) + [1] * frauds,
        }
    )
    return frame[list(REQUIRED_COLUMNS)]


def test_load_transactions_raises_when_a_required_column_is_missing(tmp_path):
    path = tmp_path / "broken.csv"
    make_frame().drop(columns=["Class"]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Class"):
        load_transactions(path)


def test_load_transactions_sorts_by_time(tmp_path):
    path = tmp_path / "shuffled.csv"
    shuffled = make_frame(50).sample(frac=1.0, random_state=7)
    shuffled.to_csv(path, index=False)

    loaded = load_transactions(path)

    assert loaded["Time"].is_monotonic_increasing


def test_split_sizes_sum_to_input():
    train, valid, test = time_split(make_frame(100))

    assert len(train) + len(valid) + len(test) == 100


def test_split_is_chronological():
    train, valid, test = time_split(make_frame(100))

    assert train["Time"].max() <= valid["Time"].min()
    assert valid["Time"].max() <= test["Time"].min()


def test_split_partitions_have_no_shared_rows():
    train, valid, test = time_split(make_frame(100))

    assert set(train.index).isdisjoint(valid.index)
    assert set(valid.index).isdisjoint(test.index)
    assert set(train.index).isdisjoint(test.index)

def test_cross_split_duplicates_is_zero_when_rows_are_unique():
    train, valid, test = time_split(make_frame(100))

    assert count_cross_split_duplicates(train, valid, test) == 0


def test_cross_split_duplicates_counts_a_row_present_in_two_splits():
    base = make_frame(100)
    train, valid, test = time_split(base)
    leaked = pd.concat([valid, train.iloc[[0]]], ignore_index=True)

    assert count_cross_split_duplicates(train, leaked, test) == 1


def test_cross_split_duplicates_ignores_repeats_inside_one_split():
    base = make_frame(100)
    train, valid, test = time_split(base)
    doubled = pd.concat([train, train.iloc[[0]]], ignore_index=True)

    assert count_cross_split_duplicates(doubled, valid, test) == 0
