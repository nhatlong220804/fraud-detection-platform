"""Serving decisions: bands, degraded behaviour, reason codes."""

import numpy as np
import pytest

from src.serving import FraudService


class StubPredictor:
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, frame):
        return np.array([[1 - self.probability, self.probability]])


class BrokenVelocity:
    def count(self, entity, now, window):
        raise RuntimeError("redis is down")


def make_service(probability: float, velocity=None) -> FraudService:
    artifact = {
        "model_version": "test-0.1",
        "threshold_version": "cost-1-20-v1",
        "threshold": 0.5,
        "review_threshold": 0.2,
        "feature_columns": ["TransactionAmt", "velocity_3600s", "ProductCD"],
        "categorical": ["ProductCD"],
        "vocabulary": {"ProductCD": {"W": 0, "C": 1, "__missing__": 2}},
    }
    return FraudService(StubPredictor(probability), artifact, velocity=velocity)


def test_high_probability_blocks():
    result = make_service(0.9).score({"TransactionAmt": 10.0, "ProductCD": "W"}, now=100)

    assert result["decision"] == "block"


def test_middle_probability_goes_to_review():
    result = make_service(0.3).score({"TransactionAmt": 10.0, "ProductCD": "W"}, now=100)

    assert result["decision"] == "review"


def test_low_probability_allows():
    result = make_service(0.01).score({"TransactionAmt": 10.0, "ProductCD": "W"}, now=100)

    assert result["decision"] == "allow"


def test_unseen_category_encodes_to_minus_one():
    service = make_service(0.1)

    frame, _ = service.build_row({"TransactionAmt": 10.0, "ProductCD": "Z"}, now=100)

    assert frame["ProductCD"].iloc[0] == -1


def test_missing_velocity_source_marks_the_response_degraded():
    service = make_service(0.1, velocity=None)

    result = service.score({"TransactionAmt": 10.0, "ProductCD": "W"}, now=100)

    assert result["degraded"] is True
    assert result["decision"] in {"allow", "review", "block"}


def test_velocity_failure_is_degraded_not_an_error():
    service = make_service(0.1, velocity=BrokenVelocity())

    result = service.score(
        {"TransactionAmt": 10.0, "ProductCD": "W", "card1": 1}, now=100
    )

    assert result["degraded"] is True


def test_reason_codes_are_empty_for_a_predictor_without_explanations():
    service = make_service(0.9)

    result = service.score({"TransactionAmt": 10.0, "ProductCD": "W"}, now=100)

    assert result["reason_codes"] == []


def test_response_carries_version_tags():
    result = make_service(0.1).score({"TransactionAmt": 10.0, "ProductCD": "W"}, now=100)

    assert result["model_version"] == "test-0.1"
    assert result["threshold_version"] == "cost-1-20-v1"


def test_threshold_comes_from_the_artifact_not_a_default():
    service = make_service(0.6)
    service.threshold = 0.7
    service.review_threshold = 0.3

    assert service.score({"TransactionAmt": 1.0, "ProductCD": "W"}, now=1)["decision"] == "review"


@pytest.mark.parametrize("amount", [0.0, 1e6])
def test_extreme_amounts_still_return_a_decision(amount):
    result = make_service(0.9).score({"TransactionAmt": amount, "ProductCD": "W"}, now=100)

    assert result["decision"] == "block"

class StubBooster:
    def predict(self, matrix, pred_contribs=False):
        import numpy as np

        # 4 features + bias. Absolute strength: index 1, then 3, then 0.
        return np.array([[1.0, 3.0, -0.2, 2.0, 0.1]])


class PredictorWithBooster(StubPredictor):
    def get_booster(self):
        return StubBooster()


def test_reason_codes_come_from_the_booster_not_from_the_method():
    artifact = {
        "model_version": "test-0.1",
        "threshold_version": "v1",
        "threshold": 0.5,
        "review_threshold": 0.2,
        "feature_columns": ["TransactionAmt", "velocity_3600s", "ProductCD", "C1"],
        "categorical": ["ProductCD"],
        "vocabulary": {"ProductCD": {"W": 0}},
    }
    service = FraudService(PredictorWithBooster(0.9), artifact)

    codes = service.reason_codes(
        __import__("pandas").DataFrame([[1.0, 0.0, 0.0, 2.0]], columns=artifact["feature_columns"])
    )

    assert codes == ["velocity_3600s", "C1", "TransactionAmt"]

def test_force_degraded_marks_the_response():
    service = make_service(0.1)

    result = service.score(
        {"TransactionAmt": 10.0, "ProductCD": "W"}, now=100, force_degraded=True
    )

    assert result["degraded"] is True
