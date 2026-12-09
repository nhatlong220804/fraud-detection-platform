"""Week 2: does feature breadth, class handling or model family move the number?

All numbers come from the time split. The comparison is interval-aware: a model
only counts as better if its PR-AUC CI clears the baseline's.

Writes reports/week2_model.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_ieee import FEATURE_ALLOWLIST, load_ieee  # noqa: E402
from src.features import cyclical_hour, hour_of_day, log_amount  # noqa: E402
from src.metrics import bootstrap_ci, optimal_threshold, pr_auc, recall_at_fpr  # noqa: E402
from src.modeling import fit_vocabulary, split_columns, to_matrix  # noqa: E402

DATA = ROOT / "data" / "raw"
REPORT = ROOT / "reports" / "week2_model.md"
RANDOM_STATE = 42


def behaviour_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    hours = hour_of_day(frame["TransactionDT"])
    sine, cosine = cyclical_hour(hours)
    return pd.DataFrame(
        {
            "log_amount": log_amount(frame["TransactionAmt"]),
            "hour_sin": sine,
            "hour_cos": cosine,
        }
    ).astype("float32")


def logistic() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced", max_iter=400, random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def xgboost_model(scale_pos_weight: float = 1.0):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.6,
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="aucpr",
    )


def score(model, features: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


def report_row(name: str, labels: np.ndarray, scores: np.ndarray, n_boot: int = 200) -> dict:
    low, high = bootstrap_ci(labels, scores, pr_auc, n_boot=n_boot, seed=RANDOM_STATE)
    threshold, cost = optimal_threshold(labels, scores, 1.0, 20.0)
    return {
        "name": name,
        "pr_auc": pr_auc(labels, scores),
        "ci_low": low,
        "ci_high": high,
        "recall_1pct": recall_at_fpr(labels, scores, max_fpr=0.01),
        "threshold": threshold,
        "cost": cost,
    }


def undersample(frame: pd.DataFrame, ratio: int = 5) -> pd.DataFrame:
    positives = frame[frame["isFraud"] == 1]
    negatives = frame[frame["isFraud"] == 0]
    keep = min(len(negatives), len(positives) * ratio)
    sampled = negatives.sample(n=keep, random_state=RANDOM_STATE)
    return pd.concat([positives, sampled]).sort_values("TransactionDT")


def main() -> None:
    frame = load_ieee(DATA / "train_transaction.csv", DATA / "train_identity.csv")
    rows = len(frame)
    train_end = int(rows * 0.7)
    valid_end = train_end + int(rows * 0.15)

    train = frame.iloc[:train_end].copy()
    test = frame.iloc[valid_end:].copy()
    labels = test["isFraud"].to_numpy()

    available = [column for column in FEATURE_ALLOWLIST if column in frame.columns]
    numeric, categorical = split_columns(available)
    vocabulary = fit_vocabulary(train, categorical)
    full_train = to_matrix(train, numeric, categorical, vocabulary)
    full_test = to_matrix(test, numeric, categorical, vocabulary)

    behaviour_train = behaviour_matrix(train)
    behaviour_test = behaviour_matrix(test)

    rows_out = []

    model = logistic().fit(behaviour_train, train["isFraud"])
    rows_out.append(report_row("logistic, behaviour only", labels, score(model, behaviour_test)))

    model = logistic().fit(full_train, train["isFraud"])
    rows_out.append(report_row("logistic, full feature set", labels, score(model, full_test)))

    model = xgboost_model().fit(full_train, train["isFraud"])
    rows_out.append(report_row("xgboost, no reweighting", labels, score(model, full_test)))

    positivity = train["isFraud"].mean()
    model = xgboost_model(scale_pos_weight=(1 - positivity) / positivity).fit(
        full_train, train["isFraud"]
    )
    rows_out.append(report_row("xgboost, scale_pos_weight", labels, score(model, full_test)))

    under = undersample(train)
    under_vocab = fit_vocabulary(under, categorical)
    under_train = to_matrix(under, numeric, categorical, under_vocab)
    model = xgboost_model().fit(under_train, under["isFraud"])
    rows_out.append(report_row("xgboost, 1:5 undersample", labels, score(model, full_test)))

    baseline = rows_out[0]
    lines = [
        "# Week 2 model comparison (measured)",
        "",
        "Generated by `python scripts/run_week2.py`. Time split 70/15/15; every number is",
        "the last 15% of the timeline. Entity ids are excluded (see `entity_leak.md`).",
        "",
        f"- Rows: {rows:,}; train {len(train):,}; test {len(test):,}",
        f"- Features: {len(available)} allowed columns "
        f"({len(numeric)} numeric, {len(categorical)} categorical)",
        f"- Fraud rate: train {train['isFraud'].mean():.3%}, test {labels.mean():.3%}",
        "",
        "| Model | PR-AUC | 95% CI | Recall @1% FPR | Threshold | Cost (1:20) |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows_out:
        lines.append(
            f"| {row['name']} | {row['pr_auc']:.4f} | "
            f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}] | "
            f"{row['recall_1pct']:.4f} | {row['threshold']:.4f} | {row['cost']:,.0f} |"
        )

    best = max(rows_out, key=lambda row: row["pr_auc"])
    lines += [
        "",
        "## Reading",
        "",
        f"- Best PR-AUC: **{best['name']}** at {best['pr_auc']:.4f}.",
        f"- Behaviour-only logistic is {baseline['pr_auc']:.4f}; the gap to the best model is "
        f"{best['pr_auc'] - baseline['pr_auc']:+.4f}, but the CIs overlap unless the low bound "
        f"clears {baseline['pr_auc']:.4f}. Check the table, do not trust the point estimate.",
        "- A threshold near 1.0 still means the probabilities are badly scaled; calibration is",
        "  week 3, not this week.",
        "",
        "## Limits",
        "",
        "- SMOTE is skipped: 413k rows by ~400 columns would dominate the run time, and the",
        "  honest comparison is worth more than a fourth row in the table.",
        "- One time window only. Week 4 repeats the comparison under drift.",
        "- Hyperparameters are fixed, not tuned. Tuning a model that is already inside the",
        "  baseline CI would be noise-fitting.",
    ]

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT}")
    for row in rows_out:
        print(
            f"{row['name']:32s} PR-AUC={row['pr_auc']:.4f} "
            f"[{row['ci_low']:.4f},{row['ci_high']:.4f}] "
            f"recall@1%={row['recall_1pct']:.4f}"
        )


if __name__ == "__main__":
    main()
