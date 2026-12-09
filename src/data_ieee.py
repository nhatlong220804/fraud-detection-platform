"""IEEE-CIS loader and entity checks.

The competition ships two tables: transactions (labels + behaviour) and identity
(device/browser signals) joined on `TransactionID`. This module keeps the join,
enforces the columns the pipeline depends on, and measures how much entity
overlap a split leaves behind.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

REQUIRED_TRANSACTION_COLUMNS: tuple[str, ...] = (
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
)

_CARD = tuple(f"card{i}" for i in range(1, 7))
_COUNT = tuple(f"C{i}" for i in range(1, 15))
_TIMEDELTA = tuple(f"D{i}" for i in range(1, 16))
_MATCH = tuple(f"M{i}" for i in range(1, 10))
_VESTA = tuple(f"V{i}" for i in range(1, 340))
_IDENTITY = tuple(f"id_{i:02d}" for i in range(1, 39))

FEATURE_ALLOWLIST: tuple[str, ...] = (
    "TransactionAmt",
    "ProductCD",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    *_COUNT,
    *_TIMEDELTA,
    *_MATCH,
    *_VESTA,
    *_IDENTITY,
)

# Raw entity ids are deliberately excluded as model features: measured in
# reports/entity_leak.md, they add +3.6 PR-AUC under a random split and nothing
# under a time split, which is memorisation rather than fraud signal. They stay
# usable for splitting and for group-level aggregates built out-of-fold.
ENTITY_COLUMNS: tuple[str, ...] = (*_CARD, "addr1", "addr2")

# Never features: the label, the row key, and raw time (it indexes the dataset).
EXCLUDED_COLUMNS: tuple[str, ...] = ("isFraud", "TransactionID", "TransactionDT")


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise with every missing column named, so one run fixes the whole gap."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")


def load_ieee(
    transactions_path: str | Path,
    identity_path: str | Path | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load IEEE-CIS transactions, optionally joining the identity table."""
    transactions = pd.read_csv(transactions_path, nrows=nrows)
    require_columns(transactions, REQUIRED_TRANSACTION_COLUMNS)

    if identity_path is not None:
        identity = pd.read_csv(identity_path, nrows=nrows)
        if "TransactionID" not in identity.columns:
            raise ValueError("identity table is missing TransactionID")
        identity = identity.drop_duplicates(subset=["TransactionID"])
        transactions = transactions.merge(identity, on="TransactionID", how="left")

    if transactions["TransactionID"].duplicated().any():
        raise ValueError("duplicate TransactionID after merge; identity join is not 1:1")

    return transactions.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)


def entity_overlap(train: pd.DataFrame, test: pd.DataFrame, entity_col: str) -> float:
    """Share of test rows whose entity also appears in train (0 = fully unseen)."""
    for frame, name in ((train, "train"), (test, "test")):
        if entity_col not in frame.columns:
            raise ValueError(f"{entity_col} missing from {name} frame")

    known = set(train[entity_col].dropna().unique())
    test_entities = test[entity_col].dropna()
    if test_entities.empty:
        return 0.0
    return float(test_entities.isin(known).mean())


def usable_features(columns: Sequence[str]) -> list[str]:
    """Keep only columns that exist at scoring time and are safe to model on."""
    return [column for column in columns if column in FEATURE_ALLOWLIST]
