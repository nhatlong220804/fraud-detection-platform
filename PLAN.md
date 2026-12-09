# P1 — Fraud Detection & Risk Scoring Platform

**Repo:** `fraud-detection-platform`  
**Thời lượng:** 5 tuần  
**Vai trò:** AI/ML Engineer (solo, production-style)

---

## 1. Project charter

### Vision
Xây dịch vụ scoring gian lận giao dịch theo thời gian thực, trả về:
- `fraud_probability`
- `decision` (allow/review/block)
- `reason_codes` (top feature)

### Người dùng
- Risk analyst xem case review.
- Hệ thống transaction monitoring gọi API.

### Non-goals
- Không xây UI đầy đủ cho analyst (chỉ dashboard nhỏ nếu có thời gian).
- Không tích hợp hệ thống ngân hàng thật.
- Không cố đạt SOTA; ưu tiên pipeline đúng, eval đúng, production-ready.

### Success metrics
- PR-AUC + bootstrap 95% CI.
- Recall@1%FPR.
- Precision@threshold, Brier score.
- Expected cost / 1k transactions.
- p95/p99 latency, RPS.
- Drift PSI/KS.

---

## 2. Tư duy thiết kế

### First principles
- Fraud là bài toán **imbalanced, chi phí bất đối xứng**, không phải accuracy.
- Quyết định cuối là **threshold + cost**, không phải model score.
- Model chỉ tốt nếu feature có sẵn tại thời điểm scoring.

### Inversion — làm sao để project fail?
- Random split → leakage → metric đẹp giả.
- Dùng feature tương lai (số dư sau giao dịch, label leakage).
- Threshold mặc định 0.5 → false positive quá cao.
- Không calibration → xác suất vô nghĩa.
- API không chịu được tải hoặc chết khi Redis down.
- Không có drift monitoring → model xuống cấp âm thầm.

### MECE
- Data: schema, quality, split, leakage.
- Model: baseline, imbalance, tuning, calibration.
- Evaluation: metric, slice, cost, explainability.
- Serving: API, feature store, latency, failure.
- Ops: CI/CD, registry, monitoring, retrain.

### Pre-mortem
6 tháng sau project bị bỏ vì:
- Metric không tái lập được.
- API không ai dùng vì thiếu reason codes.
- Không có test nên refactor hỏng.
- Không có drift alert nên model chết âm thầm.
→ Mỗi rủi ro phải có artifact tương ứng.

### Constraints
- Solo, 5–6h/ngày.
- Không GPU; dùng CPU/XGBoost.
- Dataset sample 20–30% nếu quá lớn.
- Thời gian là constraint cứng: timebox từng mục.

---

## 3. Architecture

```
Client / simulator
   -> FastAPI /score
   -> validation (Pydantic)
   -> feature service (Redis + offline parity)
   -> model (XGBoost/LightGBM + calibration)
   -> decision layer (cost threshold)
   -> response + reason codes
   -> logs/metrics/traces
   -> drift monitor -> retrain (P3)
```

### Thành phần
- `src/data.py`: load, clean, split time-based.
- `src/features.py`: feature engineering, pipeline.
- `src/train.py`: baseline + models + tuning.
- `src/evaluate.py`: metric, CI, slices, SHAP.
- `src/serve.py`: FastAPI.
- `src/features_online.py`: Redis/online features.
- `tests/`: unit, integration, contract, model behavior.
- `docs/`: architecture, ADR, test plan, model card, data card.
- `reports/`: metrics, ablation, load test, chaos.

---

## 4. Data

- **IEEE-CIS Fraud Detection** (Kaggle, ~590k transactions, ~3.5% fraud).
- **PaySim** (6M mobile money) cho streaming.
- Split **time-based**: train → valid → test theo thời gian.
- Kiểm tra:
  - duplicate transaction;
  - card/merchant overlap;
  - missing theo thời gian;
  - feature availability at scoring time.

### Data contract
- Schema: transaction id, card id, merchant, amount, timestamp, product, device, labels.
- Validation: Pandera/Pydantic.
- Không dùng label/feature tương lai.

---

## 5. 5-week execution

### Week 1 — Data, leakage, baseline, metric harness
**Tasks**
- Viết **draft** `docs/design/001-scoring-service.md`: interface `/score`, data contract, failure modes, threshold policy, cách đo. Không code API trước khi mục 5.2 (interface) và 5.4 (failure modes) xong.
- Tải sample IEEE-CIS; tạo `01_eda.ipynb`.
- EDA: fraud rate, missing, cardinality, time distribution.
- Leakage audit: entity/time/duplicate; ghi `docs/leakage_audit.md`.
- Time split; baseline Logistic Regression class_weight balanced.
- `src/metrics.py`: PR-AUC, ROC-AUC, recall@FPR, precision, Brier, bootstrap CI.
- So sánh random split vs time split; ghi chênh lệch.

**Acceptance**
- `make train-baseline` chạy.
- Report có PR-AUC + CI, recall@1%FPR.
- Leakage audit có kết luận cụ thể.
- Design doc draft qua checklist `projects/SPEC_TRACK.md` mục 6 (10 câu).

### Week 2 — Features, imbalance, models
**Tasks**
- Features: velocity 1h/24h, amount deviation, merchant risk, recency, hour/day.
- Pipeline: fit trên train, transform valid/test; no leakage.
- Imbalance ablation: class weight vs SMOTE vs undersampling vs focal loss.
- Models: RandomForest, XGBoost/LightGBM; Optuna tuning.
- Lưu experiment vào MLflow.

**Acceptance**
- Bảng ablation 4 chiến lược.
- Model tốt hơn baseline; có confusion matrix.
- Feature importance/SHAP sơ bộ.

### Week 3 — Calibration, cost threshold, explainability
**Tasks**
- Calibration: reliability diagram, Brier, Platt vs Isotonic.
- Cost matrix FN/FP; expected cost curve; chọn threshold; sensitivity.
- SHAP global/local; stability top feature qua fold.
- Slice error analysis: amount, merchant, hour, new vs known card.
- Anomaly: Isolation Forest/Autoencoder; precision@k; so supervised.

**Acceptance**
- Report calibration + cost curve.
- Threshold có lý do kinh doanh.
- Slice report + SHAP top 10.

### Week 4 — Robustness, real-time, load, chaos
**Tasks**
- Real-time features: Redis; online/offline parity test.
- Streaming: Kafka/Event Hubs + PaySim; watermark/late data.
- ONNX/quantization benchmark.
- Load test 200–500 RPS; p95/p99.
- Failure injection: Redis down, DB slow, model timeout.
- Drift PSI/KS; mô phỏng retrain.

**Acceptance**
- Load report có p95/p99/error rate.
- Chaos report: fallback hoạt động, không 5xx.
- Drift report.

### Week 5 — API, Docker, MLflow, docs, release
**Tasks**
- Đối chiếu design doc với thực tế: điền mục **"Spec vs reality"** (spec nói gì / thực tế ra sao / sửa gì / ADR nào).
- Viết 3 ADR: time split vs random, imbalance strategy, calibration + cost threshold.
- FastAPI `/score`, `/score/batch`, `/health`; Pydantic; request id.
- Dockerfile + docker-compose (API + Redis).
- MLflow tracking/registry cơ bản.
- Tests: unit, integration, contract, model behavior.
- README, architecture, model card, data card, ADR.
- Demo video 60–90s; blog draft.
- Tag `v0.1.0`; GitHub Release.

**Acceptance**
- `make serve`, `docker compose up` chạy.
- CI xanh.
- README đọc 30 giây hiểu.
- Demo có API call thật.

---

## 6. Depth checklist

### L1 Core
- [ ] Time split, baseline.
- [ ] Feature pipeline.
- [ ] XGBoost/LightGBM + FastAPI + Docker.

### L2 Rigor
- [ ] Leakage audit.
- [ ] Random vs time split delta.
- [ ] Bootstrap CI.
- [ ] Imbalance ablation.
- [ ] Calibration (Brier, reliability).
- [ ] Cost threshold + sensitivity.
- [ ] SHAP + stability.
- [ ] Slice error analysis.
- [ ] Anomaly comparison.
- [ ] Robustness (noise/perturbation).
- [ ] Uncertainty/OOD.

### L3 Production
- [ ] Redis online features + parity.
- [ ] Streaming PaySim/Kafka.
- [ ] Load 200–500 RPS.
- [ ] Chaos Redis/DB.
- [ ] ONNX/quantization.
- [ ] Drift + retrain simulation.
- [ ] Model/data card, ADR, runbook.

### L4 chọn 1
- [ ] Reproduce paper fraud/anomaly.
- [ ] Graph features transaction network.
- [ ] Cost optimization with capacity.

---

## 7. QA / test plan

- Unit: feature transform, metric, threshold, API handler.
- Integration: Redis/DB.
- Contract: request/response schema.
- Property-based: amount âm, missing field, extreme values.
- Data tests: schema, distribution, leakage.
- Model behavior: invariance, directional, minimum functionality.
- Load: Locust/k6.
- Chaos: kill Redis, latency DB.
- Regression: golden set + metric gate.

Artifacts:
- `docs/test_plan.md`
- `docs/bug_log.md`
- `docs/release_checklist.md`
- `docs/postmortem.md`

---

## 8. GitHub / CI/CD

### Repo tree
```
fraud-detection-platform/
  README.md
  Makefile
  pyproject.toml
  Dockerfile
  docker-compose.yml
  src/
  tests/
  notebooks/
  docs/
  reports/
  .github/workflows/ci.yml
```

### CI
- Python 3.11/3.12.
- ruff + pytest + coverage.
- docker build.
- Upload metrics artifact.
- On tag: build/push GHCR; optional deploy Azure Container Apps.

### Branching
- `main` protected.
- `feat/...` → PR → self-review → merge.
- Tag `v0.1.0`.

### Secrets
- Không commit `.env`, Azure credentials.
- GitHub Secrets: `AZURE_CREDENTIALS` nếu deploy.

---

## 9. Risks / pre-mortem

| Rủi ro | Cách tránh |
|---|---|
| Leakage | Time split + audit + feature availability |
| Metric ảo | CI + holdout test + slice |
| Imbalance sai | SMOTE chỉ trong train fold |
| Threshold 0.5 | Cost matrix + sensitivity |
| API chết | Chaos + fallback |
| Không tái lập | Seed, version data, MLflow |
| Scope creep | Timebox 5 tuần; bỏ L4 nếu trễ |

---

## 10. Superpowers workflow

- `brainstorming`: chốt problem, metric, non-goals trước khi code.
- `writing-plans`: biến plan này thành task 1–2h.
- `test-driven-development`: mỗi feature/API có test trước.
- `systematic-debugging`: lỗi metric/leakage phải tìm root cause, không đoán.
- `requesting-code-review`: review PR trước merge.
- `verification-before-completion`: chạy test + demo trước khi báo xong.
- `finishing-a-development-branch`: merge, tag, release.

---

## 11. Spec track — lợi thế IS (bắt buộc)

Chi tiết + checklist: `projects/SPEC_TRACK.md`. Ở P1, spec track gồm:

| Artifact | Đường dẫn | Viết khi | Xong khi |
|---|---|---|---|
| Design doc | `docs/design/001-scoring-service.md` | Week 1 (draft) | có interface, data contract, failure modes, threshold policy |
| Spec vs reality | cùng file, mục 10 | Week 5 | mỗi dòng có "spec said / reality / change made / ADR" |
| ADR 001 | `docs/adr/001-time-split.md` | Week 1 | có phương án bị loại + con số |
| ADR 002 | `docs/adr/002-imbalance.md` | Week 2 | có bảng ablation làm bằng chứng |
| ADR 003 | `docs/adr/003-calibration-threshold.md` | Week 3 | có cost curve + ngưỡng + sensitivity |
| Model card | `docs/model_card.md` | Week 5 | metric, slice, giới hạn, cách dùng |
| Data card | `docs/data_card.md` | Week 5 | nguồn, split, leakage đã kiểm |
| Runbook | `docs/runbook.md` | Week 4-5 | rollback, fallback, alert |

Quy tắc: interface và failure mode phải có **trước** khi viết API. Nếu viết sau, nó là lời biện hộ.

---

## 12. CV / interview

### CV bullets
- Built fraud detector on 590k transactions (3.5% fraud); time-based split.
- PR-AUC 0.xx (95% CI), recall 0.xx @1%FPR; 4 imbalance strategies.
- Calibration + cost threshold; false positive -xx%.
- FastAPI p95 xx ms @xxx RPS; Redis-down chaos no 5xx.
- Wrote the design doc and 3 ADRs before implementation; recorded where the design was
  wrong after measurement (spec vs reality).

### Câu hỏi
- Vì sao PR-AUC? Random vs time split?
- SMOTE đặt ở đâu?
- Threshold theo cost nào?
- Feature nào leak?
- Calibration ảnh hưởng gì?
- Redis chết thì sao?
- Drift/retrain thế nào?

---

## 13. Human check trước khi push (bắt buộc)

Mục tiêu: người đọc phải nghĩ "đứa này làm thật", không phải "con AI viết hộ".
Không phải làm văn xấu đi, mà bỏ dấu hiệu của văn bản sinh hàng loạt.

### 13.1 Dấu hiệu bị nhận ra ngay

| Dấu hiệu | Ví dụ xấu | Thay bằng |
|---|---|---|
| Mọi bullet cùng độ dài, cùng cấu trúc | 8 bullet đều 12 chữ, đều động từ + danh từ | câu dài ngắn lộn xộn, có câu cụt |
| Bold khắp nơi | **quan trọng**, **hiệu quả**, **mạnh mẽ** | chỉ bold con số hoặc kết luận |
| Tính từ rỗng | comprehensive, robust, seamless, powerful, cutting-edge | bỏ hẳn, hoặc thay bằng số |
| Mở bài kiểu blog | "In today's fast-paced world of AI..." | "Tôi cần chấm điểm giao dịch trong 100ms." |
| Liệt kê 3 gạch mọi nơi | mọi mục đều đúng 3 ý | 1 ý, hoặc 5 ý, hoặc một đoạn văn |
| Không có gì dở | toàn thành công, không có lỗi | ghi 1-2 chỗ sai đã sửa, kèm số |
| Em dash dày | — xuất hiện 4 lần/đoạn | dùng dấu phẩy, chấm, ngoặc |
| Kết bài tổng kết | "In conclusion, this project demonstrates..." | cắt luôn |

### 13.2 Thứ khiến bài đọc là thật

- **Số lẻ, có nguồn**: "0,7082" tốt hơn "khoảng 0,7". Kèm file sinh ra nó.
- **Chi tiết chỉ người làm mới biết**: tên lỗi, version, "lần đầu tôi để grid 0.05 nên
  threshold ra 0.95 và sai 19 cost".
- **Chỗ chưa chắc**: "tôi chưa kiểm được entity split vì dataset thiếu id".
- **Việc đã bỏ**: "tôi định làm X, cắt vì không map được JD nào".
- **Giọng ngôi thứ nhất**, không phải "we" giả tạo khi làm một mình.

### 13.3 Checklist 60 giây trước `git push`

- [ ] Đọc to đoạn mở đầu README. Nếu nghe như giới thiệu sản phẩm → viết lại.
- [ ] Đếm số bullet trong mỗi mục. Nếu mục nào cũng đúng 3 → phá vỡ ít nhất một mục.
- [ ] Tìm 5 từ rỗng (comprehensive, robust, seamless, leverage, powerful) → xoá.
- [ ] Kiểm mỗi con số: có file trong `reports/` sinh ra nó không? Không → xoá số.
- [ ] Có ít nhất 1 câu thừa nhận giới hạn trong README không?
- [ ] Commit message: chữ thường, ngắn, không emoji, không "🚀", không "comprehensive".
- [ ] Chạy `python scripts/human_check.py` và đọc cảnh báo.

### 13.4 Commit message

Tốt: `fix threshold grid, it stopped at 0.95`
Xấu: `feat: comprehensive implementation of robust fraud detection pipeline ✨`

Không cần thì thời quá khứ trang trọng. Viết như ghi chú cho chính mình 6 tháng sau.
