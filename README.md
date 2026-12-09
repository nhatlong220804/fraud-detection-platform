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

With `make` (Linux/macOS/CI):

```bash
make setup && make lint && make test
```

On Windows without `make`:

```powershell
.\task.ps1 setup
.\task.ps1 lint
.\task.ps1 test
```

## Layout

```
src/            # package code
tests/          # unit / integration / contract tests
docs/           # architecture, ADR, runbook, model card
reports/        # measured results (metrics, ablations, load tests)
.github/        # CI
```

## Metrics

Measured on a **time-based** test window (last 15%), baseline logistic model.
Reproduce with `python scripts/run_baseline.py`. Full report:
[`reports/metrics.md`](reports/metrics.md).

| Metric | Result | Notes |
|---|---|---|
| PR-AUC | 0.7082 | 95% bootstrap CI [0.5668, 0.8502] |
| Recall @ 1% FPR | 0.8077 | 52 frauds in the test window |
| Cost-optimal threshold (1:20) | 0.9998 | total cost 274; recall 0.75 at FPR 0.033% |
| Random-split recall @ 1% FPR | 0.9367 | +12.9 pts optimism — not quoted alone |
| Rows / frauds | 284,807 / 492 | ULB credit card, SHA-256 verified |

## Plan

See [`PLAN.md`](./PLAN.md) for the full depth checklist (core, rigor, production, research) and the week-by-week execution.
