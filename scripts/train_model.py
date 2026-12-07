"""Run a small CPU fine-tuning demonstration on the sentiment classifier."""

import argparse
import json
from pathlib import Path

import torch

from app.model import MAX_MODEL_TOKENS, SentimentModel, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = PROJECT_ROOT / "data" / "demo" / "train.json"
DEFAULT_CANDIDATE_DIR = PROJECT_ROOT / "artifacts" / "candidate-model"

BATCH_SIZE = 2
LEARNING_RATE = 0.0001
RANDOM_SEED = 42


def load_training_examples(train_file: Path = TRAIN_FILE) -> list[dict]:
    """Load labeled examples from the prepared training file."""
    with train_file.open(encoding="utf-8") as file:
        payload = json.load(file)

    if payload["split"] != "train":
        raise ValueError("Expected the training split")

    examples = payload["examples"]
    if not examples:
        raise ValueError("The training sample is empty")

    return examples


def train_model(
    train_file: Path = TRAIN_FILE,
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
) -> dict:
    """Fine-tune the classifier head and save a separate candidate."""
    if candidate_dir.exists():
        raise FileExistsError(
            f"Candidate directory already exists: {candidate_dir}. "
            "Choose a new directory to avoid overwriting the candidate."
        )

    examples = load_training_examples(train_file)

    # Limit CPU threads for the small Codespace demonstration.
    torch.set_num_threads(2)
    torch.manual_seed(RANDOM_SEED)

    # Load the same pinned model and tokenizer used by the inference service.
    sentiment_model = SentimentModel()
    model = sentiment_model.model
    tokenizer = sentiment_model.tokenizer

    # Freeze all existing weights, then enable only the classification head.
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    # Keep the frozen encoder in evaluation mode and train the classifier head.
    model.eval()
    model.classifier.train()

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
    )

    # Read the label mapping from the model instead of assuming class IDs.
    label_to_id = {
        label.lower(): int(class_id)
        for class_id, label in model.config.id2label.items()
    }

    # Shuffle reproducibly before the single training epoch.
    order = torch.randperm(len(examples)).tolist()
    shuffled_examples = [examples[index] for index in order]

    total_batches = (len(shuffled_examples) + BATCH_SIZE - 1) // BATCH_SIZE

    for start in range(0, len(shuffled_examples), BATCH_SIZE):
        batch = shuffled_examples[start : start + BATCH_SIZE]

        # Use the same text normalization as the inference service.
        texts = [preprocess_text(example["text"]) for example in batch]
        labels = torch.tensor(
            [label_to_id[example["label"]] for example in batch],
            dtype=torch.long,
        )

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )

        # Fail explicitly instead of silently truncating oversized samples.
        if inputs["input_ids"].shape[1] > MAX_MODEL_TOKENS:
            raise ValueError("A training example exceeds the model token limit")

        optimizer.zero_grad()
        output = model(**inputs, labels=labels)
        loss = output.loss
        loss.backward()
        optimizer.step()

        batch_number = start // BATCH_SIZE + 1
        print(
            f"Batch {batch_number}/{total_batches} - loss: {loss.item():.4f}",
            flush=True,
        )

    # Save the candidate separately; the API keeps using the original model.
    candidate_dir.mkdir(parents=True)
    model.save_pretrained(candidate_dir)
    tokenizer.save_pretrained(candidate_dir)

    # Return small values that an orchestration task can pass onward.
    return {
        "train_file": str(train_file),
        "example_count": len(examples),
        "candidate_dir": str(candidate_dir),
    }


def main():
    """Run training manually with an optional candidate directory."""
    parser = argparse.ArgumentParser(
        description="Fine-tune and save a separate sentiment model candidate."
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=DEFAULT_CANDIDATE_DIR,
        help="Directory where the candidate model will be saved.",
    )
    args = parser.parse_args()

    result = train_model(candidate_dir=args.candidate_dir)

    print(f"\nCandidate model saved to: {result['candidate_dir']}")
    print("The API model has not been replaced.")


if __name__ == "__main__":
    main()
