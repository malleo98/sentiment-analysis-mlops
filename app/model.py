"""Load the pinned sentiment model and run inference on input text."""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Pin the Hub revision so that the same model files can be loaded again.
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"

# RoBERTa accepts up to 512 tokens, including tokenizer-added special tokens.
MAX_MODEL_TOKENS = 512


class TextTooLongError(ValueError):
    """Report that a tokenized text exceeds the model's input limit."""


def preprocess_text(text: str) -> str:
    """Replace user mentions and URLs with the model's placeholders."""
    processed_words = []

    # Follow the model card's preprocessing example for mentions and URLs.
    for word in text.split(" "):
        if word.startswith("@") and len(word) > 1:
            word = "@user"
        elif word.startswith("http"):
            word = "http"

        processed_words.append(word)

    return " ".join(processed_words)


class SentimentModel:
    """Load the tokenizer and classifier, then reuse them for predictions."""

    def __init__(self):
        # Use the same fixed revision for both the tokenizer and the model.
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
        )

        # Switch layers such as dropout to inference behavior.
        self.model.eval()

    def predict(self, text: str) -> dict:
        """Return the predicted sentiment, score, and model revision."""
        processed_text = preprocess_text(text)

        # Count the full input before inference instead of silently truncating it.
        inputs = self.tokenizer(
            processed_text,
            return_tensors="pt",
            truncation=False,
        )

        # input_ids has one row for this request and one column per token.
        token_count = inputs["input_ids"].shape[1]

        if token_count > MAX_MODEL_TOKENS:
            raise TextTooLongError(
                f"Text contains {token_count} tokens; "
                f"the maximum is {MAX_MODEL_TOKENS}, including special tokens."
            )

        # Gradients are unnecessary when the model only produces predictions.
        with torch.inference_mode():
            logits = self.model(**inputs).logits

        # Convert the model's raw class scores into values that sum to one.
        probabilities = torch.softmax(logits, dim=-1)[0]
        predicted_class = probabilities.argmax().item()

        return {
            "label": self.model.config.id2label[predicted_class],
            "score": probabilities[predicted_class].item(),
            "model_revision": MODEL_REVISION,
        }