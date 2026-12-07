"""Inspect the public TweetEval sentiment dataset before using it."""

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"


def main():
    """Show the dataset revision, label names, and a few training examples."""
    # Record the current dataset revision so a later run can pin it explicitly.
    dataset_info = HfApi().dataset_info(DATASET_NAME)
    revision = dataset_info.sha

    print(f"Dataset: {DATASET_NAME}")
    print(f"Configuration: {DATASET_CONFIG}")
    print(f"Current revision: {revision}")

    # Streaming lets us inspect a few records without preparing the full dataset.
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split="train",
        revision=revision,
        streaming=True,
    )

    # The feature metadata defines the meaning of the numeric class labels.
    label_names = dataset.features["label"].names
    print(f"Labels: {label_names}")

    for index, example in enumerate(dataset.take(3), start=1):
        label_id = example["label"]
        print(f"\nExample {index}")
        print(f"Text: {example['text']}")
        print(f"Label: {label_id} ({label_names[label_id]})")


if __name__ == "__main__":
    main()
