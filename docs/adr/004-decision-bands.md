# ADR 004 — Decision bands

| Field | Status |
|---|---|
| Status | accepted |
| Date | 2026-12-09 |
| Related | [docs/design/001-scoring-service.md](../design/001-scoring-service.md) |

## Context

The design doc specifies three bands (allow / review / block). The artefact builder set the
review bound as `min(block_threshold, 98th percentile of validation scores)`.

Measured result: the 98th percentile is above the block threshold, so `min` returns the block
threshold and the review band has **zero width**. The service therefore returns allow or
block only, and 7.1% of a synthetic load-test mix was blocked.

## Options

| Option | How | Why not chosen |
|---|---|---|
| A. Keep allow/block | two decisions, threshold from the cost curve | simplest; matches what the data supports today |
| B. Fixed-width band below the threshold (e.g. half) | review everything from 0.021 to 0.042 | measured: that band captured 99% of synthetic traffic, which no review queue can absorb |
| C. Capacity-based band (top N% of validation) | review = scores in `[q(1-N), threshold)` | only meaningful when the block threshold sits above the capacity line; today it does not |

## Decision

Ship **A**: allow below 0.042, block at or above it. The code keeps the band machinery and
`review_threshold` in the artefact, set equal to the block threshold, so enabling option C
later is a configuration change rather than a rewrite.

## Consequences

- Positive: no unbounded review queue, and the API has one behaviour to test.
- Negative: the portfolio loses the "three-band" story the design doc promised. The
  Spec-vs-reality table records that rather than hiding it.
- Negative: a block rate of ~7% on some mixes is commercially implausible; the threshold
  needs real loss data before it can be called a policy.

## Revisit trigger

Reopen when either is true:

1. Real loss figures replace the 1:20 assumption, moving the block threshold above the 95th
   percentile of scores.
2. A review capacity is agreed (analysts per hour), which turns option C into a concrete
   quantile instead of a guess.
