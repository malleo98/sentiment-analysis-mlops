"""Evaluate the current sentiment model on the prepared validation sample."""

import json
from pathlib import Path

from sklearn.metrics import classification_report, f1_score

from app.model import SentimentModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_FILE = PROJECT_ROOT / "data" / "demo" / "validation.json"

# Keep a fixed order so that all three classes are included in the report.
LABELS = ["negative", "neutral", "positive"]


def load_examples(validation_file: Path = VALIDATION_FILE) -> list[dict]:
    """Load labeled examples from the prepared validation file."""
    with validation_file.open(encoding="utf-8") as file:
        payload = json.load(file)

    if payload["split"] != "validation":
        raise ValueError("Expected the validation split")

    examples = payload["examples"]
    if not examples:
        raise ValueError("The validation sample is empty")

    return examples


def evaluate_model(validation_file: Path = VALIDATION_FILE) -> dict:
    """Evaluate the active model and return a small, serializable result."""
    examples = load_examples(validation_file)

    # Load the pinned model once, then reuse it for every example.
    model = SentimentModel()

    expected_labels = []
    predicted_labels = []

    for index, example in enumerate(examples, start=1):
        prediction = model.predict(example["text"])

        expected_labels.append(example["label"])
        predicted_labels.append(prediction["label"])

        print(f"Evaluated {index}/{len(examples)} examples", flush=True)

    # Macro-F1 gives the same weight to each sentiment class.
    macro_f1 = f1_score(
        expected_labels,
        predicted_labels,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    # Return only compact results; the dataset remains in its JSON file.
    return {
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
    """Run the evaluation manually and display its results."""
    result = evaluate_model()

    print(f"\nValidation examples: {result['example_count']}")
    print(f"Macro-F1: {result['macro_f1']:.4f}")
    print("\nPer-class report:")
    print(result["classification_report"])


if __name__ == "__main__":
    main()
