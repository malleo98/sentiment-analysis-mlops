from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from app.model import SentimentModel, TextTooLongError


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sentiment_model = SentimentModel()
    yield


app = FastAPI(
    title="Sentiment Analysis API",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    text: str = Field(max_length=2000)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Text must not be empty")
        return value


@app.get("/health")
def health_check(request: Request):
    if not hasattr(request.app.state, "sentiment_model"):
        return {"status": "not_ready"}

    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    model = request.app.state.sentiment_model

    try:
        return model.predict(payload.text)
    except TextTooLongError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc