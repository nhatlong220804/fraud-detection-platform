# 001 — Real-time fraud scoring service

| Field | Value |
|---|---|
| Author | Nguyen Hong Nhat Long |
| Date | 2026-12-09 |
| Status | draft (week 1) |
| Project | P1 — Fraud Detection & Risk Scoring |
| Related ADRs | 001-time-split (to write), 002-imbalance, 003-calibration-threshold |
| Measured results | `reports/metrics.md`, `reports/leakage_audit.md` |

---

## 1. Problem and why now

Card-not-present fraud is rare (0.172% in the dataset measured this week) and expensive
when missed. A model that reports a probability is not a product: the business needs a
**decision** (allow / review / block), a **reason**, and a cost it can defend.

This design exists before the API code because the interface and the failure behaviour are
the parts that are expensive to change later. Week 1 measured the baseline and the split
discipline; weeks 2–5 fill in the model behind this contract.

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
| Time box | 5 weeks, solo, ~5 h/day | `PLAN.md` |
| Hardware | CPU only, no GPU | local machine |
| Dataset | 284,807 rows, 492 frauds | measured week 1 |
| Latency target | p95 ≤ 100 ms, p99 ≤ 250 ms @ 200 RPS | design target |
| Cost ratio (FP : FN) | 1 : 20 (scenario) | assumption, swept in week 3 |
| Model artefact size | ≤ 50 MB (no GPU runtime) | deployment constraint |
| Data retention | request features not persisted beyond logs | privacy default |

---

## 4. Options considered

| Option | How it works | Why rejected / chosen |
|---|---|---|
| A. Batch scoring only | nightly job scores the day's transactions | Cannot block a transaction in flight; useless for the actual decision. Rejected as the primary path, kept as `/score/batch` for backfill. |
| B. Synchronous API, model only | one HTTP call, model returns probability, threshold applied | Simple, testable, fast enough. **Chosen**, with an explicit decision layer rather than a bare threshold. |
| C. Rules first, model as tie-breaker | hand-written rules on amount/velocity, model only for the middle band | Rules are auditable and easy to explain, but they cap recall and duplicate the model's job. Rejected as primary; a **review band** keeps the useful part of the idea. |
| D. Streaming consumer (Kafka) | consume transaction events, score, publish decisions | Correct for a real bank, but adds infrastructure that hides the modelling work in 5 weeks. Deferred to week 4 as a load/robustness exercise, not the main path. |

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
  "request_id": "uuid",            # optional; server generates if absent
  "transaction": {
    "amount": 129.99,              # required, > 0, <= 100000
    "currency": "USD",             # required, ISO-4217, 3 chars
    "hour_of_day": 14,             # required, 0-23
    "features": {"V1": -1.35, ...} # required; exactly V1..V28
  }
}
Response 200:
{
  "request_id": "uuid",
  "fraud_probability": 0.0312,     # calibrated, [0,1]
  "decision": "review",            # allow | review | block
  "reason_codes": ["amount_deviation", "velocity_1h"],
  "model_version": "baseline-0.1.0",
  "threshold_version": "cost-1-20-v1"
}
Errors:
  400 malformed JSON          -> {"error": "bad_request", "detail": "..."}
  422 schema violation        -> {"error": "validation_error", "fields": [...]}
  429 rate limit              -> {"error": "rate_limited", "retry_after_s": 1}
  503 model unavailable       -> {"error": "model_unavailable", "fallback": "rules_only"}
  504 feature lookup timeout  -> {"error": "feature_timeout", "fallback": "model_only"}

POST /score/batch
Request: {"transactions": [ ... up to 1000 ... ]}
Response 200: {"results": [{...same shape as /score...}], "model_version": "..."}

GET /health
Response 200: {"status": "ok", "model_loaded": true, "redis": "ok|degraded"}
```

### 5.3 Data contract

| Field | Type | Required | Rule |
|---|---|---|---|
| `amount` | float | yes | `0 < amount <= 100000` |
| `currency` | string | yes | 3 letters, uppercase |
| `hour_of_day` | int | yes | 0–23 (replaces raw `Time`, which is dataset position) |
| `features.V1..V28` | float | yes | finite; missing → 422 |
| `Class` | — | never accepted | label must not reach the scoring path |

Output `fraud_probability` is calibrated on the validation window; uncalibrated scores are
never returned.

### 5.4 Failure modes

| Failure | Detected by | System behaviour | User sees | Alert |
|---|---|---|---|---|
| Redis down / slow | 20 ms lookup timeout | skip online features, score with offline features, mark `degraded=true` | 200 with `degraded` flag | p95 of lookup + error counter |
| Model artefact missing / corrupt | startup load check | refuse to start; container fails health check | no traffic routed (503) | deploy fails, not runtime |
| Feature vector wrong length | Pydantic validation | reject | 422 with field list | validation error rate |
| Extreme amount (1e12) | schema bound | reject | 422 | same as above |
| Traffic spike | token bucket | shed load | 429 + retry hint | RPS vs capacity |
| Model timeout (>250 ms) | per-request timer | return 504, log score anyway for replay | 504 | p99 latency |
| Bad threshold config | startup validation | refuse to start | 503 | config check at boot |

---

## 6. Decision policy

Three bands, not two, because a human review queue is cheaper than a false decline:

| Band | Condition | Action | Cost |
|---|---|---|---|
| allow | p < t_low | proceed | missed fraud possible |
| review | t_low ≤ p < t_high | hold for analyst | review cost per case |
| block | p ≥ t_high | decline | false-decline cost + friction |

Thresholds come from the cost curve computed in week 3, not from 0.5:

```text
cost(t) = FP(t) * cost_fp + FN(t) * cost_fn
t*      = argmin_t cost(t)
sensitivity: report t* for cost_fn/cost_fp ∈ {5, 10, 20, 50, 100}
```

Initial scenario: `cost_fp = 1`, `cost_fn = 20`. Week 1 measured cost-optimal `t ≈ 0.95`
on the test window — high because the baseline is poorly calibrated. Calibration in week 3
is expected to move it; if it does not, that is a finding, not a failure.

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
| PR-AUC | average precision | time-split test window | ≥ 0.70 (baseline 0.7082) | `reports/metrics.md` |
| Recall @ 1% FPR | TPR at FPR ≤ 0.01 | time-split test window | ≥ 0.80 (baseline 0.8077) | `reports/metrics.md` |
| p95 latency | request duration | 200 RPS load test | ≤ 100 ms | `reports/load_test.md` |
| Error rate | 5xx / total | load test | < 0.5% | `reports/load_test.md` |
| Degraded-path correctness | 503/504 avoided when Redis fails | chaos test | no 5xx | `reports/chaos.md` |
| Cost / 1k requests | CPU + infra estimate | load test | reported, no target | `reports/load_test.md` |

---

## 9. Risks

| Risk | Likelihood | Impact | Mitigation | Early signal |
|---|---|---|---|---|
| Baseline is too weak to defend thresholds | medium | high | tree models in week 2, calibration in week 3 | PR-AUC < 0.70 after tuning |
| Calibration shifts the operating point unpredictably | medium | medium | reliability diagram + Brier before/after | Brier worse after calibration |
| Online/offline feature skew | medium | high | parity test with the same rows through both paths | score mismatch > 1e-6 |
| Latency budget blown by reason codes | low | medium | precompute SHAP contributions, cap to top-3 | p95 > 100 ms |
| Small positive count makes CI uninformative | high | medium | report CI; add PaySim for volume in week 4 | CI width > 0.3 |

---

## 10. Open questions

- [ ] Is the review band worth the operational cost, or does it just move the problem? — decide after week 3 cost curve.
- [ ] Should `hour_of_day` be cyclical (sin/cos) instead of an integer? — test in week 2.
- [ ] Which calibration method wins here, Platt or isotonic, given 56 positives in validation? — week 3.
- [ ] Does the batch endpoint need to share the exact decision policy? — yes by default; revisit if batch is used for backfill only.

---

## 11. Spec vs reality (filled after implementation)

| Spec said | Reality was | Change made | ADR |
|---|---|---|---|
| | | | |
