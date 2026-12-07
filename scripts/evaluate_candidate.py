"""Evaluate a fine-tuned candidate on the prepared validation sample."""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.model import MAX_MODEL_TOKENS, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_FILE = PROJECT_ROOT / "data" / "demo" / "validation.json"
DEFAULT_CANDIDATE_DIR = PROJECT_ROOT / "artifacts" / "candidate-model"

LABELS = ["negative", "neutral", "positive"]


def load_examples(validation_file: Path = VALIDATION_FILE) -> list[dict]:
    """Load the labeled examples used to evaluate the baseline."""
    with validation_file.open(encoding="utf-8") as file:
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


def evaluate_candidate(
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
    validation_file: Path = VALIDATION_FILE,
) -> dict:
    """Evaluate one candidate and return a small, serializable result."""
    if not candidate_dir.is_dir():
        raise FileNotFoundError(f"Candidate not found: {candidate_dir}")

    examples = load_examples(validation_file)
    torch.set_num_threads(2)

    # Load the specified candidate from disk without contacting the Hub.
    tokenizer = AutoTokenizer.from_pretrained(
        candidate_dir,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        candidate_dir,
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

    # Return the candidate path and metric for the next orchestration task.
    return {
        "candidate_dir": str(candidate_dir),
        "validation_file": str(validation_file),
        "example_count": len(examples),
        "macro_f1": float(macro_f1),
        "classification_report": classification_report(
            expected_labels,
            predicted_labels,
            labels=LABELS,
            zero_division=0,
        ),
    }


def main():
    """Evaluate a candidate selected from the command line."""
    parser = argparse.ArgumentParser(
        description="Evaluate a saved sentiment model candidate."
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=DEFAULT_CANDIDATE_DIR,
        help="Directory containing the candidate model and tokenizer.",
    )
    args = parser.parse_args()

    result = evaluate_candidate(candidate_dir=args.candidate_dir)

    print(f"\nValidation examples: {result['example_count']}")
    print(f"Candidate macro-F1: {result['macro_f1']:.4f}")
    print("\nPer-class report:")
    print(result["classification_report"])


if __name__ == "__main__":
    main()
