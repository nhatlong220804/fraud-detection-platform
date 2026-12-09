"""Score one transaction end to end: features, model, decision, reason codes.

The service is where training and serving meet. If the online velocity numbers
disagree with the offline ones, the model quietly sees a different world; the
parity test in `tests/test_features_online.py` is the guard.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class FraudService:
    """Load an artefact directory and score raw transaction dicts."""

    def __init__(self, predictor, artifact: dict, velocity=None) -> None:
        self.predictor = predictor
        self.artifact = artifact
        self.velocity = velocity
        self.feature_columns: list[str] = artifact["feature_columns"]
        self.categorical: list[str] = artifact.get("categorical", [])
        self.vocabulary: dict[str, dict] = artifact.get("vocabulary", {})
        self.threshold: float = artifact["threshold"]
        self.review_threshold: float = artifact.get("review_threshold", self.threshold * 0.5)
        self.model_version: str = artifact["model_version"]
        self.threshold_version: str = artifact["threshold_version"]
        self._index = {name: position for position, name in enumerate(self.feature_columns)}
        self._categorical_set = set(self.categorical)
        self._velocity_columns = {
            name: position
            for position, name in enumerate(self.feature_columns)
            if name.startswith("velocity_")
        }

    @classmethod
    def load(cls, directory: str | Path, velocity=None) -> FraudService:
        from xgboost import XGBClassifier

        directory = Path(directory)
        artifact = json.loads((directory / "artifact.json").read_text(encoding="utf-8"))
        model = XGBClassifier()
        model.load_model(directory / "model.json")
        return cls(model, artifact, velocity=velocity)

    def build_array(self, transaction: dict, now: int) -> tuple[np.ndarray, bool]:
        """One float32 row, built by touching only the fields actually sent.

        A 425-column DataFrame per request costs more than the model call. Filling a
        preallocated array keeps the hot path to a handful of operations.
        """
        values = np.full(len(self.feature_columns), np.nan, dtype=np.float32)
        degraded = False

        for name, value in transaction.items():
            index = self._index.get(name)
            if index is None or name.startswith("velocity_"):
                continue
            if name in self._categorical_set:
                key = "__missing__" if value is None else value
                values[index] = float(self.vocabulary.get(name, {}).get(key, -1))
            else:
                values[index] = float(value) if value is not None else np.nan

        entity = transaction.get("card1")
        for name, index in self._velocity_columns.items():
            window = int(name.removeprefix("velocity_").removesuffix("s"))
            if self.velocity is None or entity is None:
                values[index] = 0.0
                degraded = True
                continue
            try:
                values[index] = float(self.velocity.count(entity, now, window))
            except Exception:
                values[index] = 0.0
                degraded = True

        return values.reshape(1, -1), degraded

    def build_row(self, transaction: dict, now: int) -> tuple[pd.DataFrame, bool]:
        """DataFrame view of `build_array`, kept for tests and for debugging."""
        array, degraded = self.build_array(transaction, now)
        return pd.DataFrame(array, columns=self.feature_columns), degraded

    def predict_probability(self, frame: pd.DataFrame | np.ndarray) -> float:
        """Fast path: XGBoost's inplace_predict avoids rebuilding a DMatrix per row.

        The sklearn wrapper costs ~11 ms per single-row call here; the booster is 0.2 ms.
        A scorer that cannot answer in single-digit milliseconds is not a scorer.
        """
        booster_factory = getattr(self.predictor, "get_booster", None)
        if callable(booster_factory):
            matrix = frame if isinstance(frame, np.ndarray) else frame.to_numpy(dtype="float32")
            return float(booster_factory().inplace_predict(matrix)[0])
        return float(self.predictor.predict_proba(frame)[0, 1])

    def score(self, transaction: dict, now: int, force_degraded: bool = False) -> dict:
        frame, degraded = self.build_array(transaction, now)
        degraded = degraded or force_degraded
        probability = self.predict_probability(frame)

        if probability >= self.threshold:
            decision = "block"
        elif probability >= self.review_threshold:
            decision = "review"
        else:
            decision = "allow"

        # SHAP contributions cost more than the model call itself. Only pay for them
        # when a human will look at the answer.
        reason_codes = [] if decision == "allow" else self.reason_codes(frame)

        return {
            "fraud_probability": probability,
            "decision": decision,
            "reason_codes": reason_codes,
            "degraded": degraded,
            "model_version": self.model_version,
            "threshold_version": self.threshold_version,
        }

    def reason_codes(self, frame: pd.DataFrame | np.ndarray, top_k: int = 3) -> list[str]:
        """Strongest contributors to this score, by absolute contribution.

        The sign is deliberately dropped: an analyst looking at a held transaction
        needs to know which fields to check, not which direction they pushed. At low
        probabilities every contribution is negative, and returning nothing there
        would hide the evidence the review queue is supposed to use.
        """
        try:
            from xgboost import DMatrix
        except ImportError:  # pragma: no cover - xgboost is a dependency
            return []

        booster_factory = getattr(self.predictor, "get_booster", None)
        if booster_factory is None:
            return []
        booster = booster_factory() if callable(booster_factory) else booster_factory
        if not hasattr(booster, "predict"):
            return []

        try:
            contributions = booster.predict(DMatrix(frame), pred_contribs=True)
        except Exception:
            return []

        values = contributions[0][:-1]  # last column is the bias term
        order = np.argsort(np.abs(values))[::-1][:top_k]
        return [self.feature_columns[index] for index in order if values[index] != 0]
