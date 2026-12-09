# 001 — Real-time fraud scoring service

| Field | Value |
|---|---|
| Author | Nguyen Hong Nhat Long |
| Date | 2026-12-09 |
| Status | draft (M1) |
| Project | P1 — Fraud Detection & Risk Scoring |
| Related ADRs | [001-time-split](../adr/001-time-split.md) (written), [002-imbalance](../adr/002-imbalance-and-model.md), [003-calibration](../adr/003-calibration.md) |
| Measured results | `reports/metrics.md`, `reports/leakage_audit.md` |

---

## 1. Problem and why now

Card-not-present fraud is rare (0.172% in the dataset measured in M1) and expensive
when missed. A model that reports a probability is not a product: the business needs a
**decision** (allow / review / block), a **reason**, and a cost it can defend.

This design exists before the API code because the interface and the failure behaviour are
the parts that are expensive to change later. M1 measured the baseline and the split
discipline; M2–M5 fill in the model behind this contract.

---

## 2. Goals / non-goals

- **Goal:** a synchronous scoring endpoint that returns a calibrated probability, a decision,
  and up to three reason codes in ≤100 ms p95 at 200 RPS on CPU.
- **Goal:** a decision policy whose threshold is derived from an explicit cost matrix, not 0.5.
- **Goal:** every request is traceable (request id, model version, threshold version).
- **Non-goal:** a UI for analysts. A CSV export and a small dashboard are enough.
- **Non-goal:** real bank integration, PCI scope, or card data. The service accepts
  pseudonymous features only.
- **Non-goal:** sub-10 ms latency. That would force a different architecture (in-process
  features, no network hops) and is not what this project is proving.

## 3. Constraints

| Constraint | Value | Source |
|---|---|---|
| Scope | 5 milestones, solo, ~5 h/day | `PLAN.md` |
| Hardware | CPU only, no GPU | local machine |
| Dataset | 284,807 rows, 492 frauds | measured M1 |
| Latency target | p95 ≤ 100 ms, p99 ≤ 250 ms @ 200 RPS | design target |
| Cost ratio (FP : FN) | 1 : 20 (scenario) | assumption, swept in M3 |
| Model artefact size | ≤ 50 MB (no GPU runtime) | deployment constraint |
| Data retention | request features not persisted beyond logs | privacy default |

---

## 4. Options considered

| Option | How it works | Why rejected / chosen | Evidence |
|---|---|---|---|
| A. Batch scoring only | nightly job scores the day's transactions | Cannot block a transaction in flight. Rejected as the primary path, kept as `/score/batch` for backfill. | Decision latency is per-transaction, not nightly |
| B. Synchronous API, model only | one HTTP call, returns probability, threshold applied | Simple, testable, fast enough. **Chosen**, with an explicit decision layer rather than a bare threshold. | Baseline scores 42,722 test rows in one pass; latency budget 100 ms is ~1000× a single-row predict |
| C. Rules first, model as tie-breaker | hand-written rules on amount/velocity, model for the middle band | Rules cap recall and duplicate the model's job. Rejected as primary; a **review band** keeps the useful part. | Baseline recall@1%FPR 0.8077 would be unreachable with fixed rules |
| D. Streaming consumer (Kafka) | consume events, score, publish decisions | Correct for a bank, but adds infrastructure that hides the modelling work across 5 milestones. Deferred to M4. | No throughput requirement in this project beyond 200 RPS, which one process meets |

**Chosen: B + review band.** Request → validate → features → model → decision → reason codes →
response, with a batch endpoint for backfill and a streaming simulator only for load tests.

---

## 5. Design

### 5.1 Components

```
client / simulator
   │
   ▼
POST /score ──► validation (Pydantic) ──► feature assembly (offline + Redis)
                                              │
                                              ▼
                                   model (calibrated) ──► p(fraud)
                                              │
                                              ▼
                                   decision policy (cost threshold + review band)
                                              │
                        ┌─────────────────────┴─────────────────────┐
                        ▼                                           ▼
                  reason codes (top-3)                     trace + metrics log
                        │                                           │
                        └──────────────► response  ◄────────────────┘
```

| Component | Owns |
|---|---|
| `src/api/main.py` | HTTP surface, request id, error mapping |
| `src/api/schema.py` | Pydantic request/response models |
| `src/features_online.py` | Redis lookups with a hard timeout and a defined fallback |
| `src/model.py` | load artefact, version, score batch |
| `src/decision.py` | thresholds, review band, reason codes |
| `src/metrics_log.py` | one structured log line per request |

### 5.2 Interfaces

```text
POST /score
Request  (application/json):
{
  "request_id": "8c1f...",          # optional; server generates if absent
  "transaction": {
    "amount": 129.99,               # required, 0 < amount <= 100000
    "currency": "USD",              # required, ISO-4217; only USD accepted in v1
    "hour_of_day": 14,              # required, 0-23, merchant-local time
    "features": {"V1": -1.35, ...}  # required; exactly V1..V28, all finite
  }
}
Response 200:
{
  "request_id": "8c1f...",
  "fraud_probability": 0.0312,      # calibrated on the validation window
  "decision": "review",             # allow | review | block | allow_unscored
  "reason_codes": ["amount_deviation", "velocity_1h"],
  "degraded": false,                # true when a feature source was skipped
  "model_version": "baseline-0.1.0",
  "threshold_version": "cost-1-20-v1"
}
Errors (all echo request_id):
  400 malformed JSON          -> {"request_id":..., "error": "bad_request", "detail": "..."}
  422 schema violation        -> {"request_id":..., "error": "validation_error", "fields": [...]}
  429 rate limit              -> {"request_id":..., "error": "rate_limited", "retry_after_s": 1}
  503 model not loaded        -> {"request_id":..., "error": "model_unavailable"}
  504 model timeout           -> {"request_id":..., "error": "model_timeout", "decision": "allow_unscored"}

Redis failure is NOT an error: the request succeeds with degraded=true (see 5.4).

POST /score/batch
Request:  {"transactions": [ ... up to 1000 ... ]}
Response: {"results": [ per-item result OR per-item error ], "model_version": "..."}
  - envelope malformed -> 422
  - a bad item -> 200 with {"index": i, "error": "validation_error", ...} for that item only

GET /health
Response 200: {"status": "ok", "model_loaded": true, "redis": "ok|degraded"}
```

### 5.3 Data contract

| Field | Type | Required | Rule | Consumed by the model? |
|---|---|---|---|---|
| `amount` | float | yes | `0 < amount <= 100000` (training max 19,656.53; the cap is a rejection bound, not a feature transform) | yes |
| `currency` | string | yes | ISO-4217; **only `USD` accepted in v1** (`422` otherwise, because the model was trained on one currency) | no — validated and then ignored by design |
| `hour_of_day` | int | yes | 0-23 in merchant-local time; `hour_of_day = (Time // 3600) % 24` from the transaction clock, never from `Time` raw | not yet (M2 candidate) |
| `features.V1..V28` | float | yes | finite; missing -> 422 | yes |
| `Class` | - | never accepted | label must not reach the scoring path | no |

Output `fraud_probability` is calibrated on the validation window; uncalibrated scores are
never returned.

### 5.4 Failure modes

| Failure | Detected by | System behaviour | User sees | Alert |
|---|---|---|---|---|
| Redis down / slow | 20 ms lookup timeout | **not an error**: score with offline features only and set `degraded=true` | 200, `degraded: true` | lookup p95 + degraded-rate |
| Model artefact missing / corrupt | startup load check | refuse to start; container fails health check | no traffic routed | deploy fails, not runtime |
| Feature vector wrong length | Pydantic validation | reject | 422 with field list | validation error rate |
| Extreme amount (1e12) | schema bound | reject | 422 | same as above |
| Traffic spike | token bucket (one bucket per client IP in v1) | shed load | 429 + retry hint | RPS vs capacity |
| Model inference > 300 ms | per-request timer (above the p99 target, so the 504 is outside the latency budget) | return `decision: allow_unscored`, emit a replay record | 504 with `allow_unscored` | p99 latency + unscored count |
| Bad threshold config | startup validation | refuse to start | 503 | config check at boot |

**Unscored policy (explicit):** if the model cannot answer, the transaction is **allowed**
and flagged `allow_unscored`; the decision, not an error, is returned. Rationale: blocking
every transaction during a model outage is a guaranteed false-decline storm. M4 revisits
this with a amount-tiered rule (large amounts blocked rather than allowed).

---

## 6. Decision policy

Three bands, not two, because a human review queue is cheaper than a false decline:

| Band | Condition | Action | Cost |
|---|---|---|---|
| allow | p < t_low | proceed | missed fraud possible |
| review | t_low ≤ p < t_high | hold for analyst | review cost per case |
| block | p ≥ t_high | decline | false-decline cost + friction |

Thresholds come from the cost curve computed in M3, not from 0.5:

```text
cost(t) = FP(t) * cost_fp + FN(t) * cost_fn
t*      = argmin_t cost(t)
sensitivity: report t* for cost_fn/cost_fp ∈ {5, 10, 20, 50, 100}
```

Initial scenario: `cost_fp = 1`, `cost_fn = 20`. On the current model (XGBoost on IEEE-CIS,
M3 test window) the cost minimum sits at **t = 0.0366**, total cost **25,626** over 88,581
transactions. Sensitivity: 5:1 -> 0.1798, 10:1 -> 0.0845, 20:1 -> 0.0424 on the calibrated
scale, so the threshold moves a lot with the cost assumption and must be treated as policy,
not as a property of the model.

Calibration turned out to be a non-issue for this model: raw ECE 0.0032, Brier 0.02276, and
Platt improves ECE by 0.0004 while isotonic costs 1.4 PR-AUC points through ties. Raw scores
ship; see ADR 003. The M1 numbers (t = 0.9998 on the ULB logistic baseline) were a property of
that baseline, not of the problem.

An earlier version of this section quoted 0.95, which was the **edge of a fixed 0.05-step
grid**, not the true minimum. Fixed in review; see §11.

---

## 7. Rollout and rollback

1. `docker compose up` locally: API + Redis.
2. Deploy the image by digest, not tag.
3. Rollback = redeploy the previous digest; thresholds live in config, versioned separately
   (`threshold_version` is returned in every response).
4. No database migration in P1, so rollback has no data step.

---

## 8. How we will know it works

| Metric | Definition | Measured on | Threshold | Where recorded |
|---|---|---|---|---|
| PR-AUC | average precision | time-split test window | a new model must beat the baseline's **CI lower bound 0.5668**, not the 0.7082 point estimate | `reports/metrics.md` |
| Recall @ 1% FPR | TPR at FPR <= 0.01 | time-split test window | >= 0.80 at FPR <= 0.01 (baseline 0.8077, 52 frauds) | `reports/metrics.md` |
| p95 latency | request duration | 200 RPS load test | <= 100 ms | `reports/load_test.md` |
| Error rate | 5xx / total | load test | < 0.5% | `reports/load_test.md` |
| Degraded-path correctness | no 5xx when Redis fails | chaos test | 200 with `degraded: true`; unscored rate reported | `reports/chaos.md` |
| Cost / 1k requests | CPU + infra estimate | load test | reported, no target | `reports/load_test.md` |

Note: a gate pinned to the baseline's point estimate is met by construction and detects
nothing. The PR-AUC gate therefore compares **confidence intervals**, which is the only
comparison 52 positives can support.

---

## 9. Risks

| Risk | Likelihood | Impact | Mitigation | Early signal |
|---|---|---|---|---|
| Baseline is too weak to defend thresholds | medium | high | tree models in M2, calibration in M3 | PR-AUC < 0.70 after tuning |
| Calibration shifts the operating point unpredictably | medium | medium | reliability diagram + Brier before/after | Brier worse after calibration |
| Online/offline feature skew | medium | high | parity test with the same rows through both paths | score mismatch > 1e-6 |
| Latency budget blown by reason codes | low | medium | precompute SHAP contributions, cap to top-3 | p95 > 100 ms |
| Small positive count makes CI uninformative | high | medium | report CI; add PaySim for volume in M4 | CI width > 0.3 |

---

## 10. Open questions

- [ ] Is the review band worth the operational cost, or does it just move the problem? — decide after M3 cost curve.
- [ ] Should `hour_of_day` be cyclical (sin/cos) instead of an integer? — test in M2.
- [ ] Which calibration method wins here, Platt or isotonic, given 56 positives in validation? — M3.
- [ ] Does the batch endpoint need to share the exact decision policy? — yes by default; revisit if batch is used for backfill only.

---

## 11. Spec vs reality (filled after implementation)

| Spec said | Reality was | Change made | ADR |
|---|---|---|---|
| Three bands: allow, review, block | The capacity-based bound equalled the block threshold, so the review band has zero width | Ship allow/block; the band stays configurable | ADR 004 |
| "The baseline is poorly calibrated, so the threshold sits near 1.0" | True for the M1 ULB logistic (0.9998), false for the current XGBoost (0.0366, ECE 0.0032) | Claim corrected; raw scores ship without a calibrator; calibration measured and kept as a fallback | ADR 003 |
| Platt or isotonic would be needed before a threshold means anything | Platt moves ECE by 0.0004; isotonic costs 1.4 PR-AUC points by introducing ties | Neither is applied in v1; ECE becomes a monitored metric instead | ADR 003 |
| The decision threshold is found by scanning a 0.05-0.95 grid | 0.95 was the grid's last point; the true minimum was outside it | `optimal_threshold` searches every distinct score and also considers "allow everything" | ADR 003 |
| Reference to a time-split decision | Time split was assumed correct but not written down | Written as ADR 001 with the measured optimism (+12.9 pts recall@1%FPR) as evidence | ADR 001 |
| A Redis outage returns 504 `feature_timeout` | The same section also promised a 200 with `degraded=true` | One behaviour chosen: 200 + `degraded=true`; the `degraded` field added to the response schema | - |
