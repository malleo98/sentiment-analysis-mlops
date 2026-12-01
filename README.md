# Sentiment Analysis MLOps

An end-to-end MLOps project for monitoring online reputation through English-language social media sentiment analysis. Developed for the ProfessionAI MLOps and Machine Learning in Production module.

## Project status

Initial setup. The components below are planned and will be added and documented incrementally.

## Project objective

Serve a pretrained sentiment model through an API and build the surrounding workflow for automated checks, containerization, monitoring, and periodic model evaluation. The model predicts negative, neutral, and positive sentiment.

## Planned components

- FastAPI inference service with prediction and health endpoints
- pytest tests, linting, and formatting checks
- Docker image and GitHub Actions CI/CD workflow
- Prometheus and Grafana monitoring, including an alert
- Airflow DAG for periodic evaluation and a retraining workflow

## Model and evaluation data

The project brief specifies [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), an English-language pretrained sentiment classifier. TweetEval sentiment is being considered for demonstrating evaluation. The model was fine-tuned on the TweetEval benchmark, so the evaluation protocol and its limitations will be documented.

## Documentation and setup

Installation instructions, commands, results, design decisions, and limitations will be added as the project is implemented.
