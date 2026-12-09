# Runbook — fraud scoring API

## Start

```bash
python scripts/train_artifact.py     # writes models/model.json + artifact.json
uvicorn src.api.main:app --workers 4 --port 8000
```

Docker:

```bash
docker compose up --build
curl -s localhost:8000/health
```

## Health

```bash
curl -s localhost:8000/health
# {"status":"ok","model_loaded":true,"error":null}
```

`model_loaded: false` means the artefact is missing or unreadable. The API still starts but
`/score` returns 503. Check `MODEL_DIR` and that both JSON files exist.

## Score

```bash
curl -s -X POST localhost:8000/score \
  -H 'content-type: application/json' \
  -d '{"amount":129.99,"product_cd":"W","card1":1234,"now":1000000}'
```

Expected shape:

```json
{
  "fraud_probability": 0.031,
  "decision": "allow",
  "reason_codes": [],
  "degraded": false,
  "model_version": "xgb-ieee-0.1.0",
  "threshold_version": "cost-1-20-v1"
}
```

## Symptom → action

| Symptom | Likely cause | Action |
|---|---|---|
| `/score` returns 503 | artefact missing | check `models/` exists and is mounted |
| `degraded: true` on most responses | velocity store down or entity missing | check the card field in the request; restart the store |
| p95 climbing, tps flat | request queue saturating | add workers; sequential latency is ~3 ms, so queueing is the cause |
| Scores all near 0.03 | model loaded, but the mix is unusual | compare amount distribution with training; check for upstream change |
| Sudden jump in block rate | threshold or artefact swapped | `/health` does not show version; check `model_version` in a response |

## Rollback

Images are tagged by digest in the release workflow. To roll back:

```bash
docker compose down
docker pull ghcr.io/<owner>/fraud-detection-platform:<previous-tag>
docker compose up -d
```

The artefact is versioned by `model_version` inside `artifact.json`; the response carries it,
so a wrong artefact is visible per request rather than inferred.

## Known gaps

- No Prometheus metrics endpoint yet; latency is measured by the external load test.
- The velocity store is in-process, so `--workers 4` gives four independent stores. For real
  use it belongs in Redis; the parity test is the contract to keep when moving it.
- Drift is a batch script, not a running monitor.
