# ADR 002 — Model family and class reweighting

| Field | Value |
|---|---|
| Status | accepted |
| Date | 2026-12-09 |
| Deciders | Nguyen Hong Nhat Long |
| Related design doc | [docs/design/001-scoring-service.md](../design/001-scoring-service.md) |

## Context

IEEE-CIS: 590,540 transactions, 3.50% fraud, 183 days. The time split leaves 88,581 test
rows with 3,104 frauds. Three ways to handle the 1:27.5 imbalance, plus a feature-breadth
question, were measured in one run (`reports/m2-model-comparison.md`):

| Model | PR-AUC | 95% CI | Recall @ 1% FPR |
|---|---|---|---|
| Logistic, behaviour only (amount + hour) | 0.0466 | [0.0438, 0.0504] | 0.0279 |
| Logistic, full feature set | 0.1674 | [0.1577, 0.1757] | 0.0000 |
| XGBoost, no reweighting | **0.5148** | [0.4956, 0.5306] | **0.4252** |
| XGBoost, `scale_pos_weight` | 0.4904 | [0.4705, 0.5082] | 0.4084 |
| XGBoost, 1:5 undersample | 0.4808 | [0.4621, 0.4989] | 0.4032 |

## Options

| Option | Pros | Cons | Why not chosen |
|---|---|---|---|
| A. No reweighting | simplest; PR-AUC is rank-based and reweighting does not change ranks much | probabilities stay near the base rate | **chosen**: highest PR-AUC and recall, and fewer moving parts |
| B. `scale_pos_weight` | standard recipe; helps recall at a fixed threshold in some datasets | lower PR-AUC here; another hyperparameter to defend | point estimate worse, CI overlaps |
| C. 1:5 undersample | faster training; explicit class balance | throws away 70% of legitimate behaviour, which is exactly the signal for false positives | worst of the three |
| D. SMOTE | synthesises minority rows | 413k x ~400 columns makes it dominate run time; synthetic fraud rows are not real fraud behaviour | skipped, stated as a limit rather than hidden |

## Decision

Use **XGBoost with no class reweighting** for the headline model. Keep the logistic
full-feature model as the interpretable reference. Report all three imbalance strategies in
`reports/m2-model-comparison.md` rather than only the winner.

The three XGBoost rows are **within noise of each other**: their CIs overlap. The decision is
therefore "no evidence that reweighting helps", not "reweighting hurts". The simplest option
wins by default.

## Consequences

- Positive: one fewer knob; the model can be explained in one sentence.
- Negative: none that showed up in M3 — the raw probabilities are already calibrated (ECE
  0.0032), so the cost-optimal threshold 0.0366 is close to the base rate.
- Negative: if the business cares about recall at a very tight false-positive budget, an
  unweighted model may lose a little; that is exactly what M3's cost curve will show.

## Revisit trigger

Reopen if, after calibration, the chosen threshold produces more missed fraud than the
review queue can absorb, or if precision at the operating point falls below 10%. Either
means the reweighting trade-off changed and the table should be re-run.
