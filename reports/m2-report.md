# M2 report — model, features, imbalance

**Date:** 2026-12-09
**Dataset:** IEEE-CIS, 590,540 rows, 3.50% fraud, 183 days
**Split:** time-based 70/15/15; test = last 15% (88,581 rows, 3,104 frauds)

## 1. What was measured

| Model | PR-AUC | 95% CI | Recall @ 1% FPR |
|---|---|---|---|
| Logistic, behaviour only | 0.0466 | [0.0438, 0.0504] | 0.0279 |
| Logistic, full features | 0.1674 | [0.1577, 0.1757] | 0.0000 |
| XGBoost, no reweighting | 0.5148 | [0.4956, 0.5306] | 0.4252 |
| XGBoost, `scale_pos_weight` | 0.4904 | [0.4705, 0.5082] | 0.4084 |
| XGBoost, 1:5 undersample | 0.4808 | [0.4621, 0.4989] | 0.4032 |

Features: 373 allowed columns (after excluding entity ids), 14 of them categorical and
encoded from the training vocabulary only.

## 2. What surprised me

- **Logistic on the full feature set gets recall 0.0000 at a 1% budget.** PR-AUC 0.1674 looks
  respectable, but at the operating point the business actually uses, it catches nothing. One
  metric without the other would have hidden this completely.
- **Reweighting does not help PR-AUC here.** The usual advice ("always balance your classes")
  costs 2.4 points of PR-AUC in this run. The CIs overlap, so the honest claim is "no
  evidence it helps", not "it hurts" — but the simplest option also happens to be the best one.
- **Undersampling is the worst.** Dropping 70% of legitimate transactions removes exactly the
  behaviour that teaches the model what a false positive looks like.

## 3. Decisions

| Decision | Reason | Cost if wrong |
|---|---|---|
| XGBoost, no reweighting | best point estimate, fewest knobs | may lose a little recall at very tight FPR |
| Entity ids stay out of the feature set | measured +3.6 PR-AUC inflation under random split | model cannot use "this card was fraud before" |
| Logistic kept as reference | interpretable floor | none |
| SMOTE skipped | 413k x 400 would dominate runtime | one fewer row in the ablation table |

Recorded in `docs/adr/002-imbalance-and-model.md`.

## 4. Next milestone

1. Calibration: reliability diagram, Brier, Platt vs isotonic. The cost-optimal threshold is
   0.0366, close to the 3.5% base rate, so the raw scores may already be usable — measure
   before adding a calibrator.
2. Cost curve + sensitivity over cost ratios 5, 10, 20, 50, 100.
3. Slice error analysis: amount band, product code, email domain, new vs known card.
4. SHAP: global top features and stability across two time windows.
5. Update the design doc's "Spec vs reality" with what the model actually needed.
