# Week 1 report — P1 data, leakage, baseline, metric harness

**Dates:** 2026-12-09
**Branch:** `feat/week1-data-baseline`
**Plan:** `docs/superpowers/plans/2026-12-09-p1-week1.md`

---

## 1. What was measured

| Item | Result | How |
|---|---|---|
| Dataset | 284,807 rows, 492 frauds (0.173%) | `python scripts/leakage_audit.py` |
| Exact duplicate rows | 1,081 | same |
| Duplicates across splits | **0** | `count_cross_split_duplicates` |
| Baseline PR-AUC (time split) | **0.7082**, 95% CI [0.5668, 0.8502] | `python scripts/run_baseline.py` |
| Baseline recall @ 1% FPR | **0.8077** | same |
| Random-split recall @ 1% FPR | 0.9367 (+12.9 pts) | same |
| Cost-optimal threshold (1:20) | 0.9998; total cost 274; recall 0.7500 at FPR 0.0328% | same |

## 2. What was worse than expected

- **Only 52 frauds in the test window.** The PR-AUC confidence interval is 0.28 wide.
  Any "improvement" smaller than ~0.05 in PR-AUC is inside the noise until week 4 adds volume.
- **The optimum threshold is 0.9998, not the 0.95 first reported.** 0.95 was the edge of a
  fixed 0.05-step grid, so the search never contained the minimum. That is a calibration
  symptom (probabilities are badly scaled) and a review finding, both fixed. Week 3 must
  calibrate before the threshold means anything.
- **Recall@1%FPR is the fragile metric.** A random split moves it 12.9 points while PR-AUC
  moves 1.6. Reporting only PR-AUC would have hidden the split mistake.

## 3. Decisions taken

| Decision | Why | Cost if wrong |
|---|---|---|
| ULB credit card dataset instead of IEEE-CIS | no Kaggle credentials; public file with SHA-256 | no card/merchant entities, entity leakage untestable |
| Time split is the only quoted split | measured tail optimism | slightly pessimistic numbers |
| `Time` excluded as a feature | encodes dataset position | lose time-of-day signal |
| Linear baseline kept on purpose | it is the floor every model must beat | weak absolute PR-AUC |
| Design doc written before the API | interface + failure modes are expensive to change later | doc may need revision after week 4 |

## 4. Artifacts

- `src/data.py`, `src/metrics.py`, `src/baseline.py` — 22 tests, ruff clean.
- `scripts/run_baseline.py`, `scripts/leakage_audit.py` — reproducible reports.
- `reports/metrics.md`, `reports/leakage_audit.md` — measured output.
- `docs/leakage_audit.md` — interpretation + what the dataset cannot test.
- `docs/design/001-scoring-service.md` — interface, failure modes, threshold policy.

## 5. Next week (week 2)

1. Feature engineering: velocity, amount deviation, hour-of-day (cyclical), then measure each.
2. Imbalance ablation: class weight vs undersampling vs SMOTE (inside train folds only).
3. Tree models: RandomForest, then XGBoost; beat 0.7082 PR-AUC with a CI that separates.
4. Entity-aware split if an id-bearing dataset can be obtained; otherwise record the gap.
5. ADR 002 with the ablation table as evidence.
