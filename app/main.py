"""Expose the sentiment model through a FastAPI application."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from app.model import SentimentModel, TextTooLongError


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model at startup so requests can reuse the same instance."""
    app.state.sentiment_model = SentimentModel()

    # The application serves requests while execution is paused at yield.
    yield


app = FastAPI(
    title="Sentiment Analysis API",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    """Validate the JSON body accepted by the prediction endpoint."""

    # Apply a character limit before the model tokenizes the input.
    text: str = Field(max_length=2000)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        # Strip surrounding whitespace and reject strings containing only spaces.
        value = value.strip()
        if not value:
            raise ValueError("Text must not be empty")

        return value


@app.get("/health")
def health_check(request: Request):
    """Report whether the model instance is available to the application."""
    if not hasattr(request.app.state, "sentiment_model"):
        return {"status": "not_ready"}

    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    """Classify a validated text and return its sentiment prediction."""
    model = request.app.state.sentiment_model

    try:
        return model.predict(payload.text)
    except TextTooLongError as exc:
        # Return a client error when the tokenized input exceeds the model limit.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
