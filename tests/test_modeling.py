"""Encoding rules: training-only vocabulary, unknown categories, missing values."""

import numpy as np
import pandas as pd

from src.modeling import fit_vocabulary, split_columns, to_matrix


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionAmt": [10.0, 20.0, np.nan],
            "C1": [1.0, 2.0, 3.0],
            "ProductCD": ["W", "C", "W"],
            "P_emaildomain": ["gmail.com", None, "gmail.com"],
        }
    )


def test_split_columns_separates_categorical_from_numeric():
    numeric, categorical = split_columns(["TransactionAmt", "C1", "ProductCD"])

    assert numeric == ["TransactionAmt", "C1"]
    assert categorical == ["ProductCD"]


def test_vocabulary_is_built_from_training_rows_only():
    train = make_frame()
    vocabulary = fit_vocabulary(train, ["ProductCD"])

    assert set(vocabulary["ProductCD"]) == {"W", "C"}


def test_unseen_category_becomes_unknown_not_a_reused_code():
    train = make_frame()
    vocabulary = fit_vocabulary(train, ["ProductCD"])

    matrix = to_matrix(make_frame(), ["TransactionAmt"], ["ProductCD"], vocabulary)

    unseen = to_matrix(
        pd.DataFrame({"TransactionAmt": [5.0], "ProductCD": ["Z"]}),
        ["TransactionAmt"],
        ["ProductCD"],
        vocabulary,
    )
    assert unseen["ProductCD"].iloc[0] == -1
    assert matrix["ProductCD"].notna().all()


def test_missing_category_gets_its_own_code_and_missing_number_stays_nan():
    train = make_frame()
    vocabulary = fit_vocabulary(train, ["P_emaildomain"])

    matrix = to_matrix(make_frame(), ["TransactionAmt"], ["P_emaildomain"], vocabulary)

    # Missingness is informative: it gets a learned code, not a silent zero.
    assert matrix["P_emaildomain"].iloc[1] == vocabulary["P_emaildomain"]["__missing__"]
    assert np.isnan(matrix["TransactionAmt"].iloc[2])


def test_matrix_is_float32_for_memory_on_590k_rows():
    train = make_frame()
    vocabulary = fit_vocabulary(train, ["ProductCD"])

    matrix = to_matrix(train, ["TransactionAmt", "C1"], ["ProductCD"], vocabulary)

    assert all(dtype == np.float32 for dtype in matrix.dtypes)

def test_design_matrix_ignores_unseen_categories_in_test():
    from src.design import design_matrix

    train = pd.DataFrame(
        {
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
            "ProductCD": ["W", "W", "C", "C"],
            "isFraud": [0, 0, 1, 1],
            "TransactionDT": [1, 2, 3, 4],
        }
    )
    test = pd.DataFrame(
        {
            "TransactionAmt": [50.0],
            "ProductCD": ["Z"],
            "isFraud": [0],
            "TransactionDT": [5],
        }
    )

    train_matrix, test_matrix, numeric, categorical = design_matrix(train, test)

    assert "ProductCD" in categorical
    assert test_matrix["ProductCD"].iloc[0] == -1
    assert list(train_matrix.columns) == list(test_matrix.columns)
