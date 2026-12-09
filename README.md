# Fraud Detection & Risk Scoring Platform

Real-time transaction scoring with calibrated probabilities, cost-based thresholds and reason codes.

> Status: **skeleton** — implementation follows [`PLAN.md`](./PLAN.md).
> Metrics below are filled only when measured; no invented numbers.

## Problem

Imbalanced fraud detection scored in real time, where the decision (allow / review / block) is driven by expected cost, not raw accuracy.

## Quickstart

```bash
make setup
make lint
make test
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
| _fill after measuring_ | — | — |

## Plan

See [`PLAN.md`](./PLAN.md) for the full 4-level depth checklist (core → rigor →
production → research) and the week-by-week execution.
