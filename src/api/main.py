"""Scoring API. Loads the trained artefact at startup; refuses to serve without it."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.serving import FraudService
from src.velocity import make_velocity

MODELS = Path(__file__).resolve().parents[2] / "models"

state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    velocity, store_kind = make_velocity()
    state["velocity_kind"] = store_kind
    state["velocity_degraded"] = store_kind == "memory-fallback"
    try:
        state["service"] = FraudService.load(MODELS, velocity=velocity)
        state["velocity"] = velocity
        state["loaded"] = True
    except Exception as error:  # noqa: BLE001 - a missing artefact must not crash the app
        state["loaded"] = False
        state["error"] = str(error)
    yield


app = FastAPI(title="fraud scoring", version="0.1.0", lifespan=lifespan)


class ScoreRequest(BaseModel):
    amount: float = Field(gt=0, le=100_000)
    product_cd: str | None = None
    card1: int | None = None
    features: dict[str, float] = Field(default_factory=dict)
    now: int | None = None


class ScoreResponse(BaseModel):
    fraud_probability: float
    decision: str
    reason_codes: list[str]
    degraded: bool
    model_version: str
    threshold_version: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if state.get("loaded") else "degraded",
        "model_loaded": bool(state.get("loaded")),
        "velocity_store": state.get("velocity_kind", "unknown"),
        "error": state.get("error"),
    }


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    service: FraudService | None = state.get("service")  # type: ignore[assignment]
    if service is None:
        raise HTTPException(status_code=503, detail="model_unavailable")

    transaction = {
        "TransactionAmt": request.amount,
        "ProductCD": request.product_cd,
        "card1": request.card1,
        **request.features,
    }
    now = request.now if request.now is not None else int(time.time())

    result = service.score(
        transaction, now, force_degraded=bool(state.get("velocity_degraded"))
    )
    if service.velocity is not None and request.card1 is not None:
        service.velocity.add(request.card1, now)

    return ScoreResponse(**result)
