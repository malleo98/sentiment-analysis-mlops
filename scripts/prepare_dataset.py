"""Prepare small, reproducible TweetEval samples for the training demo."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"
DATASET_REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"

# Use the dataset's numeric labels consistently throughout the pipeline.
LABEL_NAMES = ["negative", "neutral", "positive"]
EXAMPLES_PER_CLASS = 10

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "demo"


def collect_sample(split: str) -> list[dict]:
    """Collect the first valid examples for each class from one split."""
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split=split,
        revision=DATASET_REVISION,
        streaming=True,
    )

    # Confirm the dataset matches the class mapping used by the API.
    if dataset.features["label"].names != LABEL_NAMES:
        raise ValueError("Unexpected dataset label mapping")

    counts = {label_id: 0 for label_id in range(len(LABEL_NAMES))}
    examples = []

    for row in dataset:
        label_id = row["label"]
        text = row["text"].strip()

        # Keep nonempty texts within the API's character limit.
        if not text or len(text) > 2000:
            continue

        if label_id not in counts:
            raise ValueError(f"Unexpected label: {label_id}")

        if counts[label_id] >= EXAMPLES_PER_CLASS:
            continue

        examples.append(
            {
                "text": text,
                "label": LABEL_NAMES[label_id],
            }
        )
        counts[label_id] += 1

        # Stop once all three classes contain the requested number of rows.
        if all(count == EXAMPLES_PER_CLASS for count in counts.values()):
            return examples

    raise ValueError(f"Not enough examples in the {split} split: {counts}")


def save_sample(split: str, examples: list[dict], output_dir: Path) -> Path:
    """Save a sample and its provenance as a JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{split}.json"

    payload = {
        "dataset": DATASET_NAME,
        "configuration": DATASET_CONFIG,
        "revision": DATASET_REVISION,
        "split": split,
        "examples": examples,
    }

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    print(f"{split}: saved {len(examples)} examples to {output_file}")

    for label in LABEL_NAMES:
        count = sum(example["label"] == label for example in examples)
        print(f"  {label}: {count}")

    return output_file


def prepare_dataset(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict:
    """Prepare separate samples and return their paths and provenance."""
    train_file = save_sample("train", collect_sample("train"), output_dir)
    validation_file = save_sample(
        "validation",
        collect_sample("validation"),
        output_dir,
    )

    # Return small values that the orchestration workflow can pass onward.
    return {
        "train_file": str(train_file),
        "validation_file": str(validation_file),
        "dataset_revision": DATASET_REVISION,
    }


def main():
    """Prepare the samples manually in a selected output directory."""
    parser = argparse.ArgumentParser(
        description="Prepare small TweetEval sentiment samples."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the training and validation files are saved.",
    )
    args = parser.parse_args()

    result = prepare_dataset(output_dir=args.output_dir)

    print(f"\nTraining file: {result['train_file']}")
    print(f"Validation file: {result['validation_file']}")
    print(f"Dataset revision: {result['dataset_revision']}")


if __name__ == "__main__":
    main()
