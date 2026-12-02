import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MODEL_REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"

def preprocess_text(text: str) -> str:
    """Replace user mentions and URLs with the model's placeholders."""
    processed_words = []

    for word in text.split(" "):
        if word.startswith("@") and len(word) > 1:
            word = "@user"
        elif word.startswith("http"):
            word = "http"

        processed_words.append(word)

    return " ".join(processed_words)


class SentimentModel:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
        )
        self.model.eval()

    def predict(self, text: str) -> dict:
        processed_text = preprocess_text(text)

        inputs = self.tokenizer(
            processed_text,
            return_tensors="pt",
            truncation=True,
        )

        with torch.inference_mode():
            logits = self.model(**inputs).logits

        probabilities = torch.softmax(logits, dim=-1)[0]
        predicted_class = probabilities.argmax().item()

        return {
            "label": self.model.config.id2label[predicted_class],
            "score": probabilities[predicted_class].item(),
            "model_revision": MODEL_REVISION,
        }