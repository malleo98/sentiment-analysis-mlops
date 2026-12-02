# Sentiment Analysis MLOps

An end-to-end MLOps project for monitoring online reputation through English-language social media sentiment analysis. Developed for the *ProfessionAI MLOps and Machine Learning in Production* module.

## Project status

Initial setup. The components below are planned and will be added and documented incrementally.

## Project objective

Serve a pretrained sentiment model through an API and build the surrounding workflow for automated checks, containerization, monitoring, and periodic model evaluation. The model predicts negative, neutral, and positive sentiment.

## Components

- FastAPI inference service with prediction and health endpoints
- Pytest tests, linting, and formatting checks
- Docker image and GitHub Actions CI/CD workflow
- Prometheus and Grafana monitoring
- Airflow DAG for periodic evaluation and a retraining workflow

## Model and evaluation data

The project brief specifies [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), an English-language pretrained sentiment classifier. TweetEval sentiment is being considered for demonstrating evaluation; the model was fine-tuned on the TweetEval benchmark.

## Documentation and setup

## Setup

The following setup has been verified in a Linux GitHub Codespace with
Python 3.14.2.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the CPU version of PyTorch, then the remaining pinned dependencies:

```bash
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Check the installed dependencies:

```bash
python -m pip check
```

## Run the API

From the repository root, with the virtual environment activated:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The application loads the tokenizer and model at startup. The first run
downloads the model files from Hugging Face. Subsequent runs can use the
local cache.

In another terminal, check the service:

```bash
curl http://127.0.0.1:8000/health
```

Send a prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent!"}'
```

The response contains the predicted label, its score, and the model revision.

FastAPI's interactive API documentation is available at `/docs` on the
running service.

## Input handling

- The API accepts a `text` field with a maximum length of 2,000 characters.
- Empty text and text containing only whitespace are rejected.
- User mentions and URLs are normalized to `@user` and `http`, following
  the preprocessing example in the model card.
- After preprocessing, texts exceeding 512 tokens, including special tokens,
  are rejected with HTTP 422.
- The model is intended for English-language text. Its score should be
  interpreted as a model output and does not guarantee a correct prediction.

## Current limitations

This is an early implementation. Automated tests, containerization,
CI/CD, monitoring, and orchestration are planned and will be added
incrementally.
