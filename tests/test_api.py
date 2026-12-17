"""Test API responses and validation with a simulated sentiment model."""

import pytest
from fastapi.testclient import TestClient

import app.main as api
from app.model import TextTooLongError


class FakeSentimentModel:
    """Provide predictable model responses for API tests."""

    def predict(self, text: str) -> dict:
        # Simulate the model's token-limit error without loading model weights.
        if text == "too many tokens":
            raise TextTooLongError("Text contains 513 tokens; the maximum is 512.")

        return {
            "label": "positive",
            "score": 0.95,
            "model_revision": "test-revision",
        }


@pytest.fixture
def client(monkeypatch):
    """Start the application with a fake model for each test."""
    # Replace the class used by the application's startup code.
    monkeypatch.setattr(api, "SentimentModel", FakeSentimentModel)

    # Entering the context runs the application's startup lifecycle.
    with TestClient(api.app) as test_client:
        yield test_client

    # Leaving the context runs the application's shutdown lifecycle.


def test_health_returns_ok(client):
    """The health endpoint reports that the model is available."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("missing", [True, False], ids=["absent", "none"])
def test_health_returns_503_without_a_model(client, monkeypatch, missing):
    """A missing or empty model reference must fail the readiness probe."""
    # Simulate unavailable state after startup, when the API can serve requests.
    if missing:
        monkeypatch.delattr(api.app.state, "sentiment_model")
    else:
        monkeypatch.setattr(api.app.state, "sentiment_model", None)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}


def test_predict_returns_expected_response(client):
    """A valid request returns the prediction supplied by the model."""
    response = client.post(
        "/predict",
        json={"text": "The service was excellent!"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "label": "positive",
        "score": 0.95,
        "model_revision": "test-revision",
    }


# Run the same validation check for an empty string and whitespace-only input.
@pytest.mark.parametrize("text", ["", "   "])
def test_predict_rejects_empty_text(client, text):
    """Empty and whitespace-only inputs are rejected."""
    response = client.post("/predict", json={"text": text})

    assert response.status_code == 422


def test_predict_rejects_missing_text(client):
    """Requests without the required text field are rejected."""
    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_predict_rejects_text_over_character_limit(client):
    """Inputs exceeding 2,000 characters are rejected before inference."""
    response = client.post("/predict", json={"text": "a" * 2001})

    assert response.status_code == 422


def test_predict_returns_error_when_token_limit_is_exceeded(client):
    """A model token-limit error becomes an HTTP 422 response."""
    response = client.post(
        "/predict",
        json={"text": "too many tokens"},
    )

    assert response.status_code == 422
    assert "maximum is 512" in response.json()["detail"]
