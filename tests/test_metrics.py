"""Verify that API requests update the Prometheus metrics correctly."""

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
import app.main as api


class FakeSentimentModel:
    """Return a predictable result without loading the real model."""

    def predict(self, text: str) -> dict:
        return {
            "label": "positive",
            "score": 0.99,
            "model_revision": "test-revision",
        }


def metric_value(name: str, labels: dict | None = None) -> float:
    """Read a metric sample, treating a not-yet-created label as zero."""
    value = REGISTRY.get_sample_value(name, labels or {})
    return 0.0 if value is None else value


def test_prediction_metrics_track_success_and_validation_error(monkeypatch):
    """Count both HTTP responses but only the successful prediction."""
    # Replace model loading before the application lifespan starts.
    monkeypatch.setattr(api, "SentimentModel", FakeSentimentModel)

    success_labels = {"endpoint": "/predict", "status": "200"}
    error_labels = {"endpoint": "/predict", "status": "422"}
    prediction_labels = {"label": "positive"}

    # Metrics are shared within the test process, so compare changes instead
    # of assuming their initial values are zero.
    requests_ok_before = metric_value("sentiment_http_requests_total", success_labels)
    requests_error_before = metric_value("sentiment_http_requests_total", error_labels)
    predictions_before = metric_value("sentiment_predictions_total", prediction_labels)
    lengths_before = metric_value("sentiment_input_text_length_characters_count")

    with TestClient(api.app) as client:
        valid_response = client.post("/predict", json={"text": "Great service!"})
        invalid_response = client.post("/predict", json={"text": ""})
        metrics_response = client.get("/metrics")

    assert valid_response.status_code == 200
    assert invalid_response.status_code == 422
    assert metrics_response.status_code == 200

    # The endpoint must expose the same metrics that Prometheus will collect.
    assert "sentiment_predictions_total" in metrics_response.text

    assert (
        metric_value("sentiment_http_requests_total", success_labels)
        == requests_ok_before + 1
    )
    assert (
        metric_value("sentiment_http_requests_total", error_labels)
        == requests_error_before + 1
    )
    assert (
        metric_value("sentiment_predictions_total", prediction_labels)
        == predictions_before + 1
    )
    assert (
        metric_value("sentiment_input_text_length_characters_count")
        == lengths_before + 1
    )
