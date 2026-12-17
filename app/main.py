"""Expose the sentiment model and monitoring metrics through a FastAPI API."""

from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from app.model import SentimentModel, TextTooLongError

# Count requests by endpoint and HTTP status.
# Only known endpoints are recorded to avoid creating an unbounded number
# of metric labels from arbitrary paths.
HTTP_REQUESTS = Counter(
    "sentiment_http_requests_total",
    "Total HTTP requests handled by the sentiment API.",
    ["endpoint", "status"],
)

# Give Prometheus a zero baseline before the first prediction or server error.
for status_code in ("200", "422", "500"):
    HTTP_REQUESTS.labels(endpoint="/predict", status=status_code)

# Record response times in seconds. Buckets can be adjusted later after
# observing actual inference latency in the target environment.
HTTP_REQUEST_DURATION = Histogram(
    "sentiment_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ["endpoint"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)

# Count successful predictions for each of the model's three classes.
PREDICTIONS = Counter(
    "sentiment_predictions_total",
    "Total successful sentiment predictions by class.",
    ["label"],
)

# Record the character length of validated texts that produced a prediction.
TEXT_LENGTH = Histogram(
    "sentiment_input_text_length_characters",
    "Length in characters of texts successfully classified.",
    buckets=(10, 25, 50, 100, 200, 500, 1000, 1500, 2000),
)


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


@app.middleware("http")
async def record_http_metrics(request: Request, call_next):
    """Record request counts and response times for the API endpoints."""
    path = request.url.path

    # Ignore documentation, metrics scrapes, and arbitrary unknown paths.
    # This keeps the metrics focused and prevents excessive label values.
    if path not in {"/health", "/predict"}:
        return await call_next(request)

    # A monotonic clock is suitable for measuring elapsed time.
    start_time = perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # The finally block also records unexpected errors as HTTP 500.
        duration = perf_counter() - start_time
        HTTP_REQUESTS.labels(endpoint=path, status=str(status)).inc()
        HTTP_REQUEST_DURATION.labels(endpoint=path).observe(duration)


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


@app.get("/health", responses={503: {"description": "Model unavailable"}})
def health_check(request: Request, response: Response):
    """Report whether the model instance is available to the application."""
    if getattr(request.app.state, "sentiment_model", None) is None:
        # Readiness probes such as curl --fail only inspect the HTTP status.
        response.status_code = 503
        return {"status": "not_ready"}

    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    """Classify a validated text and return its sentiment prediction."""
    model = request.app.state.sentiment_model

    try:
        result = model.predict(payload.text)
    except TextTooLongError as exc:
        # Return a client error when the tokenized input exceeds the model limit.
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Record only successful predictions, without storing the input text.
    PREDICTIONS.labels(label=result["label"]).inc()
    TEXT_LENGTH.observe(len(payload.text))

    return result


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Expose the current metrics in Prometheus text format."""
    return Response(
        content=generate_latest(),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
