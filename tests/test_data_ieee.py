"""IEEE-CIS loader: transaction + identity merge, entity overlap, feature allowlist.

Synthetic fixtures only — the real files are 500MB+ and never committed.
"""

import pandas as pd
import pytest

from src.data_ieee import (
    FEATURE_ALLOWLIST,
    entity_overlap,
    load_ieee,
    require_columns,
)

TRANSACTION_MIN = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "card1"]


def make_transactions(rows: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "TransactionID": range(1000, 1000 + rows),
            "isFraud": [0] * (rows - 2) + [1] * 2,
            "TransactionDT": [3600 * i for i in range(rows)],
            "TransactionAmt": [10.0 * (i + 1) for i in range(rows)],
            "ProductCD": ["W"] * rows,
            "card1": [i % 3 for i in range(rows)],
            "C1": [1] * rows,
            "D1": [0.0] * rows,
        }
    )
    return frame


def make_identity(ids) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": list(ids),
            "DeviceType": ["desktop"] * len(ids),
            "id_01": [0.5] * len(ids),
        }
    )


def test_load_ieee_merges_identity_on_transaction_id(tmp_path):
    transactions = make_transactions(6)
    identity = make_identity(transactions["TransactionID"].iloc[:3])
    tpath = tmp_path / "train_transaction.csv"
    ipath = tmp_path / "train_identity.csv"
    transactions.to_csv(tpath, index=False)
    identity.to_csv(ipath, index=False)

    merged = load_ieee(tpath, ipath)

    assert len(merged) == len(transactions)
    assert "DeviceType" in merged.columns
    assert merged["DeviceType"].notna().sum() == 3


def test_load_ieee_works_without_an_identity_file(tmp_path):
    tpath = tmp_path / "train_transaction.csv"
    make_transactions(4).to_csv(tpath, index=False)

    merged = load_ieee(tpath)

    assert len(merged) == 4
    assert "isFraud" in merged.columns


def test_load_ieee_rejects_a_file_without_the_label(tmp_path):
    tpath = tmp_path / "train_transaction.csv"
    make_transactions(4).drop(columns=["isFraud"]).to_csv(tpath, index=False)

    with pytest.raises(ValueError, match="isFraud"):
        load_ieee(tpath)


def test_require_columns_names_every_missing_column():
    with pytest.raises(ValueError, match="isFraud, card1"):
        require_columns(pd.DataFrame({"TransactionID": [1]}), ["TransactionID", "isFraud", "card1"])


def test_entity_overlap_is_zero_between_disjoint_entities():
    train = make_transactions(6).assign(card1=[1, 1, 2, 2, 3, 3])
    test = make_transactions(6).assign(TransactionID=range(2000, 2006), card1=[7, 7, 8, 8, 9, 9])

    assert entity_overlap(train, test, "card1") == 0.0


def test_entity_overlap_counts_the_share_of_test_entities_seen_in_train():
    train = make_transactions(6).assign(card1=[1, 1, 2, 2, 3, 3])
    test = make_transactions(6).assign(TransactionID=range(2000, 2006), card1=[1, 1, 1, 9, 9, 9])

    assert entity_overlap(train, test, "card1") == pytest.approx(1 / 2)


def test_feature_allowlist_excludes_the_label_and_raw_time():
    assert "isFraud" not in FEATURE_ALLOWLIST
    assert "TransactionDT" not in FEATURE_ALLOWLIST
    assert "TransactionAmt" in FEATURE_ALLOWLIST


def test_feature_allowlist_excludes_raw_entity_ids():
    # The experiment in reports/entity_leak.md shows raw card ids inflate a random
    # split by 3.6 PR-AUC points. If they are not in the allowlist, the model built
    # from it cannot use them by accident.
    for entity in ("card1", "card2", "addr1", "addr2"):
        assert entity not in FEATURE_ALLOWLIST
