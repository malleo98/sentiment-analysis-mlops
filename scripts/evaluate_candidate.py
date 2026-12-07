"""Evaluate the fine-tuned candidate on the prepared validation sample."""

import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.model import MAX_MODEL_TOKENS, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_FILE = PROJECT_ROOT / "data" / "demo" / "validation.json"
CANDIDATE_DIR = PROJECT_ROOT / "artifacts" / "candidate-model"

LABELS = ["negative", "neutral", "positive"]


def load_examples() -> list[dict]:
    """Load the same validation examples used for the baseline."""
    with VALIDATION_FILE.open(encoding="utf-8") as file:
        payload = json.load(file)

    if payload["split"] != "validation":
        raise ValueError("Expected the validation split")

    examples = payload["examples"]
    if not examples:
        raise ValueError("The validation sample is empty")

    return examples


def predict(text: str, tokenizer, model) -> str:
    """Classify a text using the same preprocessing as the active model."""
    processed_text = preprocess_text(text)

    # Count tokens without truncating, as the API does.
    inputs = tokenizer(
        processed_text,
        return_tensors="pt",
        truncation=False,
    )

    if inputs["input_ids"].shape[1] > MAX_MODEL_TOKENS:
        raise ValueError("A validation example exceeds the model token limit")

    with torch.inference_mode():
        logits = model(**inputs).logits

    predicted_class = logits.argmax(dim=-1).item()
    return model.config.id2label[predicted_class]


def main():
    """Compare candidate predictions with the validation labels."""
    if not CANDIDATE_DIR.is_dir():
        raise FileNotFoundError(f"Candidate not found: {CANDIDATE_DIR}")

    examples = load_examples()
    torch.set_num_threads(2)

    # Load the candidate from disk without contacting Hugging Face.
    tokenizer = AutoTokenizer.from_pretrained(
        CANDIDATE_DIR,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        CANDIDATE_DIR,
        local_files_only=True,
    )
    model.eval()

    expected_labels = []
    predicted_labels = []

    for index, example in enumerate(examples, start=1):
        expected_labels.append(example["label"])
        predicted_labels.append(predict(example["text"], tokenizer, model))
        print(f"Evaluated {index}/{len(examples)} examples", flush=True)

    macro_f1 = f1_score(
        expected_labels,
        predicted_labels,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    print(f"\nValidation examples: {len(examples)}")
    print(f"Candidate macro-F1: {macro_f1:.4f}")
    print("\nPer-class report:")
    print(
        classification_report(
            expected_labels,
            predicted_labels,
            labels=LABELS,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
