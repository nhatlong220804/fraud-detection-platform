# ADR 004 — Decision bands and the threshold policy

| Field | Value |
|---|---|
| Status | accepted (supersedes the earlier zero-width band) |
| Date | 2026-12-10 |
| Related | [docs/design/001-scoring-service.md](../design/001-scoring-service.md), [reports/m5-decision-policy.md](../../reports/m5-decision-policy.md) |

## Context

The design doc derives the threshold from a cost curve. Measured on the test window with
cost_fp = 1 and cost_fn = 20:

| Policy | Threshold | Traffic blocked | Frauds caught | Legit blocked |
|---|---|---|---|---|
| Cost-optimal (1:20) | 0.0420 | **13.31%** | 2,212 / 3,083 (71.7%) | 4,443 |
| Capacity 2% (shipped) | 0.2779 | **2.38%** | 1,325 / 3,083 (43.0%) | 785 |
| Capacity 1% | 0.7886 | 1.06% | 781 (25.3%) | 105 |
| Capacity 0.5% | 0.9576 | 0.54% | 417 (13.5%) | 26 |

Blocking 13% of card traffic is not something a bank can do, whatever the arithmetic says.
The cost ratio is an assumption; the capacity is an operational fact.

The earlier artefact set `review_threshold = min(block_threshold, quantile(0.98))`, which
collapsed the review band to zero width and left the service with allow/block only.

## Options

| Option | How | Why not chosen |
|---|---|---|
| A. Cost threshold as shipped | block at 0.042 | 13% block rate is unstaffable and commercially implausible |
| B. Capacity policy | block the top 2%, review the next 2% | **chosen**: stated assumption instead of an invented cost ratio |
| C. Capacity policy at 1% | block the top 1% | defensible, but leaves 25% recall; kept as a configurable alternative |
| D. Three bands sized by analyst throughput | review = `[q(1-c), q(1-b))` | this is option B; the earlier bug was computing the band on the wrong side of the threshold |

## Decision

Ship **capacity 2% block / 2% review**: block above 0.2779, review between 0.1211 and
0.2779, allow below. The cost curve is still computed and stored in `artifact.policy` so the
1:20 assumption stays visible rather than disappearing.

Known trade-off, stated rather than hidden: recall at the shipped threshold is 43.0%, down
from 71.7% at the cost threshold.

## Consequences

- Positive: a block rate a team can actually operate, and a review band that exists.
- Positive: the disagreement between the two policies is now a report, not a mystery.
- Negative: recall looks worse than the model can deliver when someone quotes the cost
  threshold. The model card and README both say which threshold is shipped.
- Negative: 2% is still a guess until a staffing plan exists.

## Revisit trigger

Reopen when real loss data replaces the 1:20 assumption, or when a review capacity is
agreed in cases per hour. Either one turns the capacity guess into a measurement. Also
reopen if the block rate drifts above 3% on live traffic, which means the score distribution
moved and the quantile no longer means what it did on the validation window.
