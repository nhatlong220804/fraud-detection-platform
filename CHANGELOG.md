# Changelog

## v0.1.0 — 2026-12-09

First runnable version: scoring API, trained artefact, measured reports.

### Added

- Data contract with a hash manifest for IEEE-CIS and the ULB credit card file.
- Time-based split with duplicate and entity checks (`docs/leakage_audit.md`).
- Metric harness: PR-AUC, recall at a false-positive budget, bootstrap CI, expected cost.
- Models: logistic baseline, XGBoost with three class-handling variants (ADR 002).
- Calibration measurement: raw, Platt, isotonic (ADR 003). Raw scores ship.
- Velocity features computed offline and online with a parity test.
- `POST /score`, `GET /health`, decision + reason codes, degraded path.
- Dockerfile and compose file; model artefact tracked so a clone can serve.
- Model card, data card, runbook, decision-band ADR.

### Measured

- PR-AUC 0.5109 (95% CI [0.4956, 0.5306]), recall@1%FPR 0.4346.
- Load: 607 req/s, p95 118 ms at 4 uvicorn workers.
- Drift: 9 of 394 features above PSI 0.25.

### Known issues

- p95 misses the 100 ms target; queueing under concurrency, not model time.
- Review band collapsed to zero width (ADR 004).
- Velocity store is per-process; Redis is not wired yet.
- No Prometheus endpoint.
- 75% of rows have no identity data, so device features are sparse.
