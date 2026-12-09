# Data card — IEEE-CIS

| Field | Value |
|---|---|
| Source | Kaggle competition `ieee-fraud-detection`, downloaded via API |
| Tables | `train_transaction.csv` (590,540 x 394), `train_identity.csv` (144,233 x 41) |
| Join | `TransactionID`, one identity row per transaction at most |
| Period | 183 days of transactions, seconds offset in `TransactionDT` |
| Label | `isFraud`, chargeback-derived, arrives after the fact |
| Hash | recorded in `data/manifest.json` |

## What is in it

- Amount, product code, card and address entities (`card1`..`card6`, `addr1/2`), distance
  fields, purchaser and recipient email domains.
- C1–C14: counts (how many cards/addresses tied to the payment instrument).
- D1–D15: time deltas from previous transactions.
- M1–M9: match flags between transaction fields.
- V1–V339: engineered features from the competition organiser, undocumented.
- Identity table: device type, device info, browser and OS signals for 24.4% of rows.

## Problems measured here

| Check | Result |
|---|---|
| Duplicate `TransactionID` | 0 |
| Fraud rate | 3.50% (20,663 / 590,540) |
| Identity coverage | 24.4% |
| Fraud rate by day | 0.0%–2.06% across hourly buckets in the earlier audit |
| Entity overlap, time split | `card1` 98.63%, `card2` 100%, `addr1` 100% |
| Features drifting (PSI >= 0.25) | 9 of 394 between train and test windows |

The entity overlap is high under both split strategies, so overlap is not the lever; using
entity ids as features is (`reports/entity_leak.md`).

## What is missing

- No merchant category in a usable form, no chargeback reason, no refunds.
- No real timestamps: `TransactionDT` is seconds from the start of the file, with no
  timezone, so hour-of-day is only meaningful relative to the file.
- Labels are delayed in reality; this dataset gives them immediately, which flatters any
  monitoring design that assumes instant feedback.

## Handling rules used in this project

- Raw CSVs are never committed; `scripts/download_data.py` fetches and hashes them.
- Entity ids are excluded from features but kept for velocity computation and audit.
- Train/valid/test is chronological; no row appears in two splits (asserted in the audit).
