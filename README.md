# Sentiment Analysis MLOps

An MLOps project for monitoring online reputation through sentiment analysis
of English-language social media text.

The project is being developed for the **MLOps and Machine Learning in
Production** module of the ProfessionAI AI Engineering program.

## Project objective

The goal is to build a reproducible system around a pretrained sentiment
classifier. The system exposes predictions through an API and includes
automated checks, containerization, CI/CD, monitoring, and an Airflow
workflow for model evaluation and retraining.

The classifier assigns one of three labels to an input text:

- `negative`
- `neutral`
- `positive`

## Project status

The following components have been implemented and verified:

- A FastAPI inference service with prediction, health, and metrics endpoints.
- A pretrained model and tokenizer loaded once at application startup.
- A fixed model revision for reproducibility.
- Input validation and preprocessing.
- Automated API, preprocessing, model, and metrics tests.
- Black formatting and Flake8 linting configuration.
- A Docker image containing the API and the pinned model files.
- A GitHub Actions workflow for code checks, image verification, and
  publication to GitHub Container Registry.
- A Docker Compose monitoring stack with Prometheus and Grafana.
- A provisioned Grafana dashboard and a Prometheus-managed alert, tested
  for activation and recovery.
- An Airflow DAG that prepares a small dataset, evaluates the current model,
  trains a candidate, and evaluates the candidate.
- A weekly schedule configured for the Airflow DAG.

A final review and reproducibility check of the complete system is still
planned.

## Model

The project uses the pretrained model specified in the project brief:

[cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)

The model is intended for sentiment analysis of English social media text.
The application loads both the model and its tokenizer from the fixed revision
defined in `app/model.py`:

```text
3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7
```

The sentiment score is a model output. It does not guarantee that the
prediction is correct.

## Project structure

```text
sentiment-analysis-mlops/
├── .github/
│   └── workflows/
│       └── ci-cd.yml
├── app/
│   ├── main.py
│   └── model.py
├── dags/
│   └── sentiment_pipeline.py
├── monitoring/
│   ├── alert_rules.yml
│   ├── prometheus.yml
│   └── grafana/
│       ├── dashboards/
│       │   └── sentiment-overview.json
│       └── provisioning/
│           ├── dashboards/
│           │   └── dashboard-provider.yml
│           └── datasources/
│               └── prometheus.yml
├── scripts/
│   ├── evaluate_candidate.py
│   ├── evaluate_model.py
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── run_pipeline_step.py
│   └── train_model.py
├── tests/
│   ├── test_api.py
│   ├── test_metrics.py
│   └── test_model.py
├── .dockerignore
├── .flake8
├── .gitignore
├── compose.yaml
├── Dockerfile
├── README.md
├── requirements-training.txt
└── requirements.txt
```

Generated datasets, candidate model files, local Airflow data, and virtual
environments are not committed to the repository.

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

The additional dependencies required for dataset preparation and retraining
are described in the [Airflow workflow](#airflow-workflow) section.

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

Expected response after the model has loaded:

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

FastAPI provides interactive documentation at the `/docs` endpoint:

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
docker run -d \
  --name sentiment-api \
  -p 127.0.0.1:8002:8000 \
  sentiment-analysis-api:local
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

The model files are included in the image. At runtime, `HF_HUB_OFFLINE=1`
makes the application use the cached files without contacting the Hugging
Face Hub.

Stop and remove the container when finished:

```bash
docker stop sentiment-api
docker rm sentiment-api
```

The monitoring stack also uses local port `8002`. Stop the standalone
container before starting the stack, or configure a different host port.

## Tests and code quality

Run all automated tests from the repository root:

```bash
python -m pytest tests/ -v
```

The suite includes:

- API contract and validation tests using a simulated model.
- Text preprocessing tests.
- Integration tests that load the pretrained model and test its behavior.
- A metrics test using a simulated model.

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

## CI/CD

GitHub Actions runs the CI/CD workflow defined in
`.github/workflows/ci-cd.yml`.

The workflow:

1. Runs formatting and linting checks and automated tests.
2. Builds the Docker image after the checks succeed.
3. Starts the container and checks the health and prediction endpoints.
4. On pushes to `main`, publishes the image to GitHub Container Registry
   with a commit-specific tag and the `latest` tag.

The public package is available at:

```text
ghcr.io/malleo98/sentiment-analysis-mlops
```

Publishing an image makes it available for download. It does not by itself
deploy a continuously running online service.

### Optional Hugging Face deployment

Deployment to Hugging Face Spaces is not implemented. A possible extension
would create a Docker Space, configure the application port, verify the
deployed endpoints, and update the Space from GitHub Actions after successful
checks.

Authentication credentials would be stored as GitHub Actions secrets rather
than committed to the repository. Account eligibility, costs, resource
limits, and idle behavior would need to be checked before activation.

## Monitoring and alerting

The monitoring stack is defined in `compose.yaml` and includes:

- **FastAPI**, which exposes service and prediction metrics at `/metrics`.
- **Prometheus**, which collects metrics every 15 seconds and stores them
  in a Docker volume with a seven-day retention setting.
- **Grafana**, which reads metrics from Prometheus and provisions the
  `Sentiment Analysis - Overview` dashboard from version-controlled files.

The dashboard covers API scrape availability, HTTP request rates by endpoint
and status, estimated request latency p95, predicted sentiment classes,
and average input text length. Rates and percentile estimates can be
imprecise when request volumes are low.

### Run the monitoring stack

From the repository root, start the services:

```bash
docker compose up -d
```

Check their status:

```bash
docker compose ps
```

The services are available on the following local addresses:

- API: `http://127.0.0.1:8002`
- Prometheus: `http://127.0.0.1:9090`
- Grafana: `http://127.0.0.1:3000`

In GitHub Codespaces, use the forwarded URLs shown in the **Ports** tab.
Access Grafana with the credentials configured for the local instance.
On a fresh default Grafana installation, the initial credentials are
`admin` / `admin`; change the password at first login.

The Compose configuration uses a specific published API image digest.
When the API changes, the digest must be updated to use a newer image.

Stop the services when finished:

```bash
docker compose down
```

The named volumes are preserved by this command, so the Prometheus and
Grafana data remain available for the next start.

### Alert

The Prometheus-managed rule `SentimentApiUnavailable` enters the firing
state when Prometheus cannot scrape the API metrics endpoint for two
consecutive minutes. The two-minute threshold is a demonstration choice
that reduces alerts caused by brief interruptions; a real service would
select it according to its availability objectives.

The rule was tested by stopping the API, observing the pending and firing
states, restarting the API, and confirming that the rule returned to
inactive. The rule detects failed metric scrapes, which can be caused by
the API, the metrics endpoint, or connectivity. It does not verify
prediction quality. Prometheus must itself be running to evaluate the
rule, and no external notification destination is configured.

### Drift monitoring limitations

Changes in input text length and predicted class distribution can signal
changes worth investigating, but they do not prove data drift or model
degradation. Predicted sentiment can also change because users' opinions
actually change.

A more complete data-drift analysis would compare features such as text
length, language, vocabulary, or embeddings against a versioned reference
dataset. Investigating concept drift would require reliable, time-stamped
labels and periodic comparisons of model quality, including macro-F1 and
per-class metrics. These automated drift analyses are not yet implemented.

## Airflow workflow

The DAG in `dags/sentiment_pipeline.py` demonstrates a periodic model
evaluation and retraining workflow:

1. **Prepare data**: create small training and validation samples from
   TweetEval.
2. **Evaluate the current model**: measure its macro-F1 on the validation
   sample.
3. **Train a candidate**: fine-tune a candidate model using the training
   sample.
4. **Evaluate the candidate**: calculate its macro-F1 on the same validation
   sample and compare it with the current model.

Each run saves its dataset samples, result files, and candidate model in a
separate directory under `artifacts/airflow-runs/`. Airflow passes small
results and file paths between tasks; model weights and dataset samples remain
on disk.

The candidate is not automatically deployed and does not replace the model
used by the API.

### Dataset

The workflow uses the `sentiment` configuration of the public
[cardiffnlp/tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval)
dataset, pinned to revision:

```text
b3a375baf0f409c77e6bc7aa35102b7b3534f8be
```

The demonstration prepares 30 training examples and 30 validation examples,
with 10 examples per sentiment class in each sample. These small samples keep
the workflow practical on a CPU but are not sufficient for a reliable
production evaluation.

### Setup the ML environment

The Airflow tasks execute the ML scripts using the project's `.venv`
environment. After completing the [Setup](#setup) section, install the
additional training dependencies:

```bash
python -m pip install -r requirements-training.txt
```

Check the environment:

```bash
python -m pip check
```

### Setup and run Airflow

Airflow runs in a separate virtual environment from the ML scripts. From the
repository root, create the environment:

```bash
python -m venv .venv-airflow
```

Activate it:

```bash
source .venv-airflow/bin/activate
```

Install the Airflow version used for the demonstration:

```bash
python -m pip install "apache-airflow==3.4.0"
```

Configure Airflow to use local runtime data and the project's DAG directory:

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
```

Start Airflow:

```bash
airflow standalone
```

Leave this terminal running. Open the Airflow interface at
`http://127.0.0.1:8080`, or use the forwarded port URL in a Codespace.
Use the credentials generated by the local Airflow installation.

In the interface, open `sentiment_pipeline` and use **Trigger DAG** to run it
manually. Inspect the task logs to see the evaluation results. The monitoring
stack does not need to be running for this workflow.

To stop the local Airflow processes, return to the terminal running
`airflow standalone` and press **Ctrl+C**.

### Schedule

The DAG is configured with `@weekly`, equivalent to `0 0 * * 0`: it is
scheduled weekly on Sunday at 00:00 UTC. `catchup=False` prevents Airflow
from creating all historical runs since the configured start date.

A scheduled run requires Airflow to be running and the DAG to be unpaused.
A stopped Codespace cannot run the workflow at the scheduled time.

### Demonstration result

In a manual run on the 30-example validation sample:

- Current model macro-F1: **0.8982**.
- Candidate model macro-F1: **0.8251**.

The candidate scored lower in this run. These figures illustrate the workflow;
the small sample does not support a reliable production decision.

### Workflow limitations

- The same pinned public dataset is used for each run. This demonstrates
  dataset preparation but does not collect new production data.
- The workflow retrains a candidate on every run, without a conditional
  retraining decision.
- The candidate and current model are evaluated on a small sample. A larger,
  independent evaluation would be needed before considering deployment.
- Comparing the scores does not automatically promote or deploy a candidate.
- Each run creates a candidate model on disk, so available storage should be
  monitored and old generated artifacts managed when no longer needed.
- The local Airflow setup demonstrates orchestration; it is not a
  production-ready deployment.

## Current limitations

- The model is intended for English social media text. Its performance on
  other languages and domains requires separate evaluation.
- A single sentiment label can miss sarcasm, ambiguity, or different opinions
  about multiple entities in the same text.
- The preprocessing follows a simple space-separated normalization strategy.
- The service rejects inputs above its character and token limits.
- The monitoring stack is intended for a local demonstration; it does not
  provide external alert notifications or automated drift detection.
- The retraining workflow uses small demonstration samples and does not
  automatically deploy a candidate.

## Author

Matteo Casella