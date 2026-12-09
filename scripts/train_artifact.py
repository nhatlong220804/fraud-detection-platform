"""Train the serving artefact: model, threshold, vocabulary, versions.

The threshold comes from the validation window, never from test. Metrics on test
are written into the artefact for reference only, so a reader can see what the
shipped object was expected to do.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_ieee import load_ieee  # noqa: E402
from src.design import design_matrix  # noqa: E402
from src.features_online import add_velocity_features  # noqa: E402
from src.metrics import optimal_threshold, pr_auc, recall_at_fpr  # noqa: E402

DATA = ROOT / "data" / "raw"
MODELS = ROOT / "models"
WINDOWS = (3600, 86_400)
COST_FP, COST_FN = 1.0, 20.0
# The cost-optimal threshold blocks 13% of traffic, which no bank can staff or
# absorb. Ship a capacity-constrained threshold instead and report the recall it costs.
BLOCK_CAPACITY = 0.02
REVIEW_CAPACITY = 0.04


def main() -> None:
    frame = load_ieee(DATA / "train_transaction.csv", DATA / "train_identity.csv")
    velocity = add_velocity_features(
        frame, windows=WINDOWS, entity_col="card1", time_col="TransactionDT"
    )
    frame = pd.concat([frame, velocity], axis=1)
    velocity_columns = [f"velocity_{window}s" for window in WINDOWS]

    rows = len(frame)
    train_end = int(rows * 0.7)
    valid_end = train_end + int(rows * 0.15)
    train = frame.iloc[:train_end]
    valid = frame.iloc[train_end:valid_end]
    test = frame.iloc[valid_end:]

    train_x, valid_x, numeric, categorical = design_matrix(
        train, valid, extra_numeric=velocity_columns
    )
    _, test_x, _, _ = design_matrix(train, test, extra_numeric=velocity_columns)

    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.6,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        eval_metric="aucpr",
    ).fit(train_x, train["isFraud"])

    valid_labels = valid["isFraud"].to_numpy()
    valid_scores = model.predict_proba(valid_x)[:, 1]
    cost_threshold, cost_value = optimal_threshold(
        valid_labels, valid_scores, COST_FP, COST_FN
    )
    threshold = float(np.quantile(valid_scores, 1 - BLOCK_CAPACITY))
    review_threshold = min(threshold, float(np.quantile(valid_scores, 1 - REVIEW_CAPACITY)))

    test_labels = test["isFraud"].to_numpy()
    test_scores = model.predict_proba(test_x)[:, 1]

    MODELS.mkdir(parents=True, exist_ok=True)
    model.save_model(MODELS / "model.json")

    from src.modeling import fit_vocabulary

    artifact = {
        "model_version": "xgb-ieee-0.1.0",
        "threshold_version": "capacity-2pct-v2",
        "threshold": threshold,
        "review_threshold": review_threshold,
        "policy": {
            "mode": "capacity",
            "block_capacity": BLOCK_CAPACITY,
            "review_capacity": REVIEW_CAPACITY,
            "cost_threshold": cost_threshold,
            "cost_at_cost_threshold": cost_value,
        },
        "feature_columns": list(train_x.columns),
        "numeric": numeric,
        "categorical": categorical,
        "vocabulary": {
            column: {str(key): value for key, value in mapping.items()}
            for column, mapping in fit_vocabulary(train, categorical).items()
        },
        "velocity_windows": list(WINDOWS),
        "trained_rows": len(train),
        "test_metrics": {
            "pr_auc": pr_auc(test_labels, test_scores),
            "recall_at_1pct_fpr": recall_at_fpr(test_labels, test_scores, max_fpr=0.01),
        },
    }
    (MODELS / "artifact.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    print(f"model -> {MODELS / 'model.json'}")
    print(f"threshold={threshold:.4f} rows={len(train):,} features={len(train_x.columns)}")
    print(f"test PR-AUC={artifact['test_metrics']['pr_auc']:.4f} "
          f"recall@1%={artifact['test_metrics']['recall_at_1pct_fpr']:.4f}")


if __name__ == "__main__":
    main()
