# Sentiment Analysis MLOps

An MLOps project for monitoring online reputation through sentiment analysis
of English-language social media text.

The project is being developed for the **MLOps and Machine Learning in
Production** module of the ProfessionAI AI Engineering program.

## Project objective

The goal is to build a reproducible system around a pretrained sentiment
classifier. The system exposes predictions through an API and will include
automated checks, containerization, monitoring, and a periodic model
evaluation and retraining workflow.

The classifier assigns one of three labels to an input text:

- `negative`
- `neutral`
- `positive`

## Project status

The following components have been implemented:

- A FastAPI inference service with prediction and health endpoints.
- A pretrained model and tokenizer loaded once at application startup.
- A fixed model revision for reproducibility.
- Input validation and preprocessing.
- Automated API, preprocessing, and model integration tests.
- Black formatting and Flake8 linting configuration.
- A Docker image containing the API and the pinned model files.

The following components are planned:

- CI/CD with GitHub Actions.
- A monitoring stack with a Grafana dashboard and an alert.
- An Airflow workflow for periodic evaluation and retraining.

## Model

The project uses the pretrained model specified in the project brief:

[cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)

The model is intended for sentiment analysis of English social media text.
The application loads both the model and its tokenizer from the fixed revision
defined in `app/model.py`.

The sentiment score is a model output. It does not guarantee that the
prediction is correct.

## Project structure

```text
sentiment-analysis-mlops/
├── app/
│   ├── main.py          # FastAPI application and endpoints
│   └── model.py         # Preprocessing, model loading, and inference
├── tests/
│   ├── test_api.py      # API contract tests with a simulated model
│   └── test_model.py    # Preprocessing and real-model integration tests
├── .flake8              # Flake8 configuration
├── .gitignore           # Files and directories excluded from Git
├── README.md            # Project documentation
└── requirements.txt     # Pinned Python dependencies
├── .dockerignore        # Files excluded from the Docker build context
├── Dockerfile           # Instructions for building the API image
```

## Setup

The following procedure has been verified in a Linux GitHub Codespace with
Python 3.14.2.

### 1. Clone the repository

```bash
git clone https://github.com/malleo98/sentiment-analysis-mlops.git
cd sentiment-analysis-mlops
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install the CPU version of PyTorch first:

```bash
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

Then install the dependencies listed in `requirements.txt`:

```bash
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

The application loads the tokenizer and model during startup. The first run
downloads the model files from Hugging Face. Subsequent runs can use the local
cache.

The service must finish starting before it can process requests.

### Health check

In another terminal, run:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

### Sentiment prediction

Send a text to the prediction endpoint:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent!"}'
```

The response contains the predicted label, the score for that label, and the
model revision. For example:

```json
{
  "label": "positive",
  "score": 0.98,
  "model_revision": "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
}
```

The score above is rounded for illustration. The actual response contains the
value returned by the model.

### Interactive API documentation

FastAPI provides interactive documentation at the `/docs` endpoint.

When running locally, open:

```text
http://127.0.0.1:8000/docs
```

In a Codespace, use the forwarded port URL provided by VS Code.

## Input handling

- The request body must contain a `text` field.
- Empty strings and strings containing only whitespace are rejected.
- Input text is limited to 2,000 characters.
- User mentions and URLs are normalized to `@user` and `http`, following the
  preprocessing example in the model card.
- After preprocessing, input exceeding 512 tokens, including special tokens,
  is rejected with HTTP 422.
- The API returns the model revision with every successful prediction.

## Run with Docker

Build the image from the repository root:

```bash
docker build -t sentiment-analysis-api:local .
```

The build installs the pinned dependencies and downloads the tokenizer and
model files for the revision defined in `app/model.py`. An internet connection
is required during the first build.

Run the container:

```bash
docker run -d --name sentiment-api -p 127.0.0.1:8002:8000 sentiment-analysis-api:local
```

Check the application logs:

```bash
docker logs sentiment-api
```

Once startup is complete, check the service:

```bash
curl http://127.0.0.1:8002/health
```

Send a prediction request:

```bash
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

The model files are included in the image. At runtime,
`HF_HUB_OFFLINE=1` makes the application use the cached files without
contacting the Hugging Face Hub.

Stop and remove the container when finished:

```bash
docker stop sentiment-api
docker rm sentiment-api
```

## Tests and code quality

Run all automated tests from the repository root:

```bash
python -m pytest tests/ -v
```

The suite includes:

- API contract and validation tests using a simulated model.
- Text preprocessing tests.
- Integration tests that load the pretrained model and exercise the API.

The real-model tests require the model files to be available in the local
Hugging Face cache or downloadable from the Hub.

Check formatting with Black:

```bash
python -m black --check app tests
```

Check code quality with Flake8:

```bash
python -m flake8 app tests
```

To apply Black formatting locally:

```bash
python -m black app tests
```

## Current limitations

- The model is intended for English social media text. Its performance on
  other languages and domains requires separate evaluation.
- A single sentiment label can miss sarcasm, ambiguity, or different opinions
  about multiple entities in the same text.
- The preprocessing follows a simple space-separated normalization strategy.
- The service currently rejects inputs above its character and token limits.

## Author

Matteo Casella