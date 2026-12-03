"""Test text preprocessing and inference with the pretrained model."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import MAX_MODEL_TOKENS, MODEL_REVISION, preprocess_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello @matteo", "Hello @user"),
        ("Visit https://example.com", "Visit http"),
        ("Thanks @matteo! Visit https://example.com", "Thanks @user Visit http"),
        ("The package arrived on Tuesday.", "The package arrived on Tuesday."),
    ],
)
def test_preprocess_text(text, expected):
    """Normalize mentions and URLs while preserving ordinary text."""
    assert preprocess_text(text) == expected


@pytest.fixture(scope="module")
def real_model_client():
    """Start the API once and reuse the real model across integration tests."""
    # Entering the context runs the application's startup and loads the model.
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    ("text", "expected_label"),
    [
        (
            "The service was excellent and the delivery was very fast!",
            "positive",
        ),
        (
            "The service was terrible and my order arrived broken.",
            "negative",
        ),
    ],
)
def test_real_model_predicts_clear_sentiment(
    real_model_client,
    text,
    expected_label,
):
    """Check the API response for clearly positive and negative examples."""
    response = real_model_client.post("/predict", json={"text": text})

    assert response.status_code == 200

    prediction = response.json()

    assert prediction["label"] == expected_label
    assert 0.0 <= prediction["score"] <= 1.0
    assert prediction["model_revision"] == MODEL_REVISION


def test_real_tokenizer_rejects_text_over_token_limit(real_model_client):
    """Reject text that exceeds the token limit after preprocessing."""
    text = "a " * 511

    # Check that this example actually exceeds the model limit while staying
    # within the API's separate character limit.
    tokenizer = real_model_client.app.state.sentiment_model.tokenizer
    processed_text = preprocess_text(text.strip())
    token_count = len(tokenizer(processed_text, truncation=False)["input_ids"])

    assert len(text) <= 2000
    assert token_count > MAX_MODEL_TOKENS

    response = real_model_client.post("/predict", json={"text": text})

    assert response.status_code == 422
    assert "maximum is 512" in response.json()["detail"]
