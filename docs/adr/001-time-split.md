# ADR 001 — Split by time, not at random

| Field | Value |
|---|---|
| Status | accepted |
| Date | 2026-12-09 |
| Deciders | Nguyen Hong Nhat Long |
| Related design doc | [docs/design/001-scoring-service.md](../design/001-scoring-service.md) |

## Context

The dataset holds 284,807 transactions over 48 hours with 492 frauds (0.173%). A model
trained to score the *next* transaction cannot be validated by a split that lets it see the
future. The binding constraint is the measured gap between the two split strategies:

| Strategy | PR-AUC | Recall @ 1% FPR |
|---|---|---|
| Time split | 0.7082 | 0.8077 |
| Random split | 0.7244 | 0.9367 |
| Gap | +0.0162 | **+0.1290** |

## Options

| Option | Pros | Cons | Why not chosen |
|---|---|---|---|
| A. Random 70/15/15 | every split has the same fraud rate; maximal data use | lets the model learn from transactions that happened after the ones it is scored on | inflates the operating-point metric by 12.9 points; unusable as a headline number |
| B. Time 70/15/15 | mirrors deployment | later windows may have different fraud rate and volume; smaller effective test | **chosen**: it is the only split whose number a bank could reproduce |
| C. Entity + time (card/merchant) | catches the classic same-card leak | impossible on this dataset: no card or merchant id | attempted and blocked; recorded as a gap, not skipped silently |

## Decision

Every reported number comes from the time split (first 70% train, next 15% validation, last
15% test, chronological, no row in two splits). The random split is computed once per run
and reported **only** as the optimism measurement.

## Consequences

- Positive: the headline metric is defensible; the gap itself becomes a portfolio finding.
- Negative: 52 frauds in test gives a PR-AUC interval 0.28 wide, so small improvements are
  not distinguishable until week 4 adds volume.
- Harder later: any feature using `Time` must be rebuilt as a cyclical feature, because the
  raw column encodes dataset position.

## Revisit trigger

Reopen if an id-bearing dataset (IEEE-CIS, PaySim) becomes available: then the split must be
**entity + time**, and the random-split gap should be re-measured. Also reopen if the
validation-window PR-AUC and test-window PR-AUC diverge by more than 0.1 — that would mean
the two windows are not comparable and the 15% validation slice is too small.
