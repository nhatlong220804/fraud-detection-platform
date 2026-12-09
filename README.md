# Fraud Detection & Risk Scoring Platform

[![ci](https://github.com/nhatlong220804/fraud-detection-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/nhatlong220804/fraud-detection-platform/actions/workflows/ci.yml)

Real-time transaction scoring with calibrated probabilities, cost-based thresholds and reason codes.

> Status: **skeleton** - implementation follows [`PLAN.md`](./PLAN.md).
> Metrics are filled only when measured; no invented numbers.

## Problem

Imbalanced fraud detection scored in real time, where the decision (allow / review / block) is driven by expected cost, not raw accuracy.

## Design docs

This project is written **spec-first**. Start from
[`docs/design/000-template.md`](docs/design/000-template.md) and
[`docs/adr/000-template.md`](docs/adr/000-template.md).
Live design: [`docs/design/001-scoring-service.md`](docs/design/001-scoring-service.md).
Leakage audit: [`docs/leakage_audit.md`](docs/leakage_audit.md).
Quality bar: `projects/SPEC_TRACK.md`.

## Quickstart

```bash
python scripts/download_data.py --source ieee     # ~120 MB zip, needs a Kaggle token
python scripts/train_artifact.py                  # writes models/model.json
uvicorn src.api.main:app --port 8000
curl -s localhost:8000/health
```

Docker:

```bash
docker compose up --build
```

Docs: [model card](docs/model_card.md), [data card](docs/data_card.md),
[runbook](docs/runbook.md), [design](docs/design/001-scoring-service.md),
[ADRs](docs/adr), [changelog](CHANGELOG.md).

## Images and deploy

Tagging runs `.github/workflows/release.yml`: tests, then builds and pushes
`ghcr.io/nhatlong220804/fraud-detection-platform:v0.1.0`. Verified on the v0.1.0 tag.

For a public URL, Render reads `render.yaml` from this repo:

1. Render dashboard → New → Blueprint → pick this repo.
2. It builds the same Dockerfile and health-checks `/health`.

The free plan gives 512 MB, which is tight for XGBoost with two workers; if it restarts under
load, drop to one worker or move to the starter plan. The image is not deployed by CI because
that needs an account token this repo does not have.

## Layout

```
src/            # package code
tests/          # unit / integration / contract tests
docs/           # architecture, ADR, runbook, model card
reports/        # measured results (metrics, ablations, load tests)
.github/        # CI
```

## Datasets

| Dataset | Size | Fraud rate | Use |
|---|---|---|---|
| **IEEE-CIS** (`train_transaction` + `train_identity`) | 590,540 transactions, 183 days | 3.50% | primary — has card, address, email and device entities |
| ULB credit card | 284,807 transactions, 48 hours | 0.173% | M1 baseline, kept for the leakage comparison |

Both are fetched by `python scripts/download_data.py --source ieee|creditcard`; hashes and
row counts land in `data/manifest.json`. Raw CSVs are never committed.

## Metrics

**Current model (IEEE-CIS, time split, last 15%).** Reproduce:
`python scripts/run_m2.py` → [`reports/m2-model-comparison.md`](reports/m2-model-comparison.md).

| Model | PR-AUC | 95% CI | Recall @ 1% FPR |
|---|---|---|---|
| XGBoost, no reweighting | **0.5148** | [0.4956, 0.5306] | **0.4252** |
| XGBoost, scale_pos_weight | 0.4904 | [0.4705, 0.5082] | 0.4084 |
| XGBoost, 1:5 undersample | 0.4808 | [0.4621, 0.4989] | 0.4032 |
| Logistic, full features | 0.1674 | [0.1577, 0.1757] | 0.0000 |
| Logistic, amount + hour only | 0.0466 | [0.0438, 0.0504] | 0.0279 |

The threshold is still ~1.0, which means the probabilities are not calibrated yet. M3
fixes that before any cost decision is taken.

## Baseline numbers (ULB credit card, M1)

Kept for the split comparison only. Full report: [`reports/metrics.md`](reports/metrics.md).

| Metric | Result | Notes |
|---|---|---|
| PR-AUC | 0.7082 | 95% bootstrap CI [0.5668, 0.8502] |
| Recall @ 1% FPR | 0.8077 | 52 frauds in the test window |
| Cost-optimal threshold (1:20) | 0.9998 | total cost 274; recall 0.75 at FPR 0.033% |
| Random-split recall @ 1% FPR | 0.9367 | +12.9 pts optimism — not quoted alone |
| Rows / frauds | 284,807 / 492 | SHA-256 verified |

## Entity leakage (IEEE-CIS)

`python scripts/entity_leak.py` → [`reports/entity_leak.md`](reports/entity_leak.md)

| Split | Behaviour only (PR-AUC) | Behaviour + card one-hot |
|---|---|---|
| Time | 0.0466 | 0.0718 |
| Random | 0.0454 | **0.1080** |

Reading: with entity ids available, a random split adds **+3.6 points** of PR-AUC that a time
split does not (+0.0 for behaviour-only features). That is memorisation of the card, not fraud
prediction — so entity ids stay out of the feature allowlist.

## Calibration and cost (M3)

`python scripts/run_m3.py` → [`reports/m3-calibration.md`](reports/m3-calibration.md)

| Scores | Brier | ECE | Threshold at 1:20 |
|---|---|---|---|
| raw | 0.02276 | 0.0032 | 0.0366 |
| Platt | 0.02279 | 0.0028 | 0.0424 |
| isotonic | 0.02276 | 0.0027 | 0.0437 |

The raw XGBoost probabilities are already calibrated, so no calibrator ships. Isotonic costs
1.4 PR-AUC points by creating ties. Cost sensitivity: 5:1 → 0.1798, 10:1 → 0.0845,
20:1 → 0.0424 (Platt scale). Decision: [ADR 003](docs/adr/003-calibration.md).

## Serving (M4)

`python -m uvicorn src.api.main:app --workers 4` → `POST /score`, `GET /health`.
The artefact is built by `python scripts/train_artifact.py` and is not committed.

Load test: 6,000 requests, 4 uvicorn workers, 4 client processes × 10 concurrency.

| Metric | Result | Target |
|---|---|---|
| Throughput | **607 req/s** | ≥ 200 |
| p50 | 48.1 ms | — |
| p95 | **118.1 ms** | ≤ 100 |
| 5xx rate | 0% | < 0.5% |

Throughput clears the target; p95 does not. Sequential latency is ~3 ms, so the gap is
queueing under concurrency, not model time. Worst case earlier (every request in review,
99% SHAP calls) was 114 req/s at p95 845 ms.

Drift: 394 numeric features, 9 above PSI 0.25 between the train and test windows
(`id_13` 3.04, `V152` 1.38, `V160` 1.33). See [`reports/m4-drift.md`](reports/m4-drift.md).

## Plan

See [`PLAN.md`](./PLAN.md) for the full depth checklist (core, rigor, production, research) and the milestone-by-milestone execution.
