"""Evaluate the current sentiment model on the prepared validation sample."""

import json
from pathlib import Path
from sklearn.metrics import classification_report, f1_score
from app.model import SentimentModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_FILE = PROJECT_ROOT / "data" / "demo" / "validation.json"

# Keep a fixed order so that all three classes are included in the report.
LABELS = ["negative", "neutral", "positive"]


def load_examples() -> list[dict]:
    """Load the labeled examples prepared by prepare_dataset.py."""
    with VALIDATION_FILE.open(encoding="utf-8") as file:
        payload = json.load(file)

    if payload["split"] != "validation":
        raise ValueError("Expected the validation split")

    examples = payload["examples"]
    if not examples:
        raise ValueError("The validation sample is empty")

    return examples


def main():
    """Compare model predictions with the validation labels."""
    examples = load_examples()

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

    print(f"\nValidation examples: {len(examples)}")
    print(f"Macro-F1: {macro_f1:.4f}")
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
