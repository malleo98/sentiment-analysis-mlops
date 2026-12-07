"""Run a small CPU fine-tuning demonstration on the sentiment classifier."""

import json
from pathlib import Path

import torch

from app.model import MAX_MODEL_TOKENS, SentimentModel, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = PROJECT_ROOT / "data" / "demo" / "train.json"
CANDIDATE_DIR = PROJECT_ROOT / "artifacts" / "candidate-model"

BATCH_SIZE = 2
LEARNING_RATE = 0.0001
RANDOM_SEED = 42


def load_training_examples() -> list[dict]:
    """Load the labeled examples prepared from the training split."""
    with TRAIN_FILE.open(encoding="utf-8") as file:
        payload = json.load(file)

    if payload["split"] != "train":
        raise ValueError("Expected the training split")

    examples = payload["examples"]
    if not examples:
        raise ValueError("The training sample is empty")

    return examples


def main():
    """Fine-tune the classifier head and save a separate candidate."""
    if CANDIDATE_DIR.exists():
        raise FileExistsError(
            f"Candidate directory already exists: {CANDIDATE_DIR}. "
            "Move or remove the previous candidate before running again."
        )

    examples = load_training_examples()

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

        # Fail explicitly instead of silently truncating an oversized sample.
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
    CANDIDATE_DIR.mkdir(parents=True)
    model.save_pretrained(CANDIDATE_DIR)
    tokenizer.save_pretrained(CANDIDATE_DIR)

    print(f"\nCandidate model saved to: {CANDIDATE_DIR}")
    print("The API model has not been replaced.")


if __name__ == "__main__":
    main()
