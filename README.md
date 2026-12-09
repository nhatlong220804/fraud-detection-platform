# Fraud Detection & Risk Scoring Platform

Real-time transaction scoring with calibrated probabilities, cost-based thresholds and reason codes.

> Status: **skeleton** - implementation follows [`PLAN.md`](./PLAN.md).
> Metrics are filled only when measured; no invented numbers.

## Problem

Imbalanced fraud detection scored in real time, where the decision (allow / review / block) is driven by expected cost, not raw accuracy.

## Design docs

This project is written **spec-first**. Start from
[`docs/design/000-template.md`](docs/design/000-template.md) and
[`docs/adr/000-template.md`](docs/adr/000-template.md); the first real design doc is due in
week 1, and it gets a "Spec vs reality" section after measurement. Quality bar:
`projects/SPEC_TRACK.md`.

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

| Metric | Result | Notes |
|---|---|---|
| _fill after measuring_ | - | - |

## Plan

See [`PLAN.md`](./PLAN.md) for the full depth checklist (core, rigor, production, research) and the week-by-week execution.
