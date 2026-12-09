# ADR 003 — Calibration and the cost threshold

| Field | Value |
|---|---|
| Status | accepted |
| Date | 2026-12-09 |
| Deciders | Nguyen Hong Nhat Long |
| Related design doc | [docs/design/001-scoring-service.md](../design/001-scoring-service.md) |

## Context

The design doc assumed the model's probabilities would be badly scaled, because the M1
baseline (logistic on the ULB file) needed a threshold of 0.9998 to minimise cost. That
assumption was carried into M2 as "the threshold is still near 1.0".

Measured on the current model (XGBoost on IEEE-CIS, calibration fit on the validation
window, scored on the last 15%):

| Scores | PR-AUC | Recall @1% FPR | Brier | ECE | Threshold (1:20) |
|---|---|---|---|---|---|
| raw | 0.5148 | 0.4252 | 0.02276 | 0.0032 | 0.0366 |
| Platt | 0.5148 | 0.4252 | 0.02279 | 0.0028 | 0.0424 |
| isotonic | 0.5006 | 0.4230 | 0.02276 | 0.0027 | 0.0437 |

## Options

| Option | Pros | Cons | Why not chosen |
|---|---|---|---|
| A. Ship raw scores | already calibrated (ECE 0.0032); no extra object to version; threshold 0.0366 is close to the 3.5% base rate and easy to explain | if the model is retrained, the scale can move silently | **chosen**, with a monitor on ECE |
| B. Platt scaling | slightly better ECE, smooth and invertible, keeps ranking | adds a fitted artefact that must be versioned with the model | kept as the fallback if ECE exceeds 0.02 |
| C. Isotonic | best ECE, no shape assumption | creates ties, which cost 1.4 PR-AUC points here; overfits small windows | rejected for now, revisited with more calibration data |

## Decision

Return **raw XGBoost probabilities**. Keep `src/calibration.py` and the measurement in
`reports/m3-calibration.md`, and re-run it whenever the model or the data window changes.
Thresholds come from the cost curve on raw scores; at 1:20 the threshold is 0.0366.

The earlier statement that "the threshold sits near 1.0" was wrong for this model. It was
true for the ULB logistic baseline in M1 and should not have been carried forward.

## Consequences

- Positive: one fewer artefact to version; the probability is meaningful without translation.
- Negative: no guarantee it stays calibrated after drift or retraining, so ECE has to be
  monitored (M4) rather than assumed.
- Negative: isotonic is off the table until there is more calibration data, which weakens the
  "we tried everything" claim. The table is the evidence, not a promise.

## Revisit trigger

Reopen if ECE on a new window exceeds 0.02, or if the calibration curve shows a monotone gap
larger than 0.05 in any bin above p = 0.2. At that point Platt (option B) is the first thing
to try.
