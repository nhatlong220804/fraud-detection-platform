# Model card — fraud scoring (xgb-ieee-0.1.0)

| Field | Value |
|---|---|
| Version | `xgb-ieee-0.1.0` |
| Type | XGBoost binary classifier, 250 trees, depth 6, histogram method |
| Artefact | `models/model.json` (1.3 MB), `models/artifact.json` |
| Trained | 2026-12-09, 413,378 rows, 3.5% fraud |
| Threshold | 0.2779 (2% of validation traffic blocked); review band starts at 0.1211 |

## Intended use

Score a card-not-present transaction at authorisation time and return a probability, a
decision and the strongest contributing fields. Built as a portfolio artefact to show the
whole path from data audit to a served API, not for production fraud losses.

## Not intended for

- Real money. No PCI scope, no merchant integration, no chargeback feedback loop.
- Explaining fraud in business language: the input features are PCA-anonymised.
- Detecting fraud rings that need graph or device-network features.

## Training data

IEEE-CIS, 590,540 transactions over 183 days, 20,663 frauds (3.50%). Identity data covers
24.4% of rows. Time-based split: first 70% train, next 15% calibration, last 15% test.
Raw entity ids (`card1`..`card6`, `addr1`, `addr2`) are excluded from the feature set; see
`reports/entity_leak.md` for why.

## Measured performance (test window, last 15%)

| Metric | Value |
|---|---|
| PR-AUC | 0.5109 |
| Recall @ 1% FPR | 0.4346 |
| Brier | 0.02276 |
| ECE | 0.0032 |

Baseline for comparison: logistic on amount and hour, PR-AUC 0.0466. The gain is mostly
feature breadth, not the model family (`reports/m2-model-comparison.md`).

## Limitations

- The cost-optimal threshold blocks 13.3% of test traffic, which is not deployable. The
  shipped threshold is a capacity policy instead; the cost curve is kept in `policy` inside
  the artefact so the assumption stays visible.
- The review band collapsed: the capacity-based bound equals the block threshold, so the
  service only returns allow or block. See ADR 004.
- Identity features are missing for 75% of rows, so the model is weaker on those rows.
- 9 of 394 numeric features drift above PSI 0.25 between the train and test windows
  (`reports/m4-drift.md`); the model has not been retrained on drift yet.
- Calibration holds on one window. ECE must be re-measured after drift.

## Ethical and legal notes

- No protected attributes are used; the dataset is anonymised.
- False declines harm customers. The cost matrix treats a missed fraud as 20× a false
  decline; that ratio is an assumption and should be challenged.
- Reason codes expose anonymised feature names only, so a human reviewer cannot infer
  personal data from them.
