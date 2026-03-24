"""
Inference pipeline for sentiment classification.
"""

import torch
from transformers import AutoTokenizer
from src.model import SentimentClassifier, get_device


class SentimentPredictor:
    """
    Inference wrapper for the trained sentiment classifier.
    """

    LABEL_MAP = {0: "Negative", 1: "Positive"}

    def __init__(self, model_path, model_name="distilbert-base-uncased", max_length=128):
        """
        Load trained model for inference.

        Args:
            model_path: path to saved model directory
            model_name: HuggingFace model name (must match training)
            max_length: max sequence length (must match training)
        """
        self.device = get_device()
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = SentimentClassifier(model_name=model_name)
        state_dict = torch.load(
            f"{model_path}/model.pt", map_location=self.device
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text):
        """
        Predict sentiment for a single text.

        Args:
            text: input string

        Returns:
            dict with 'label', 'confidence', 'probabilities'
        """
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)

        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()

        return {
            "label": self.LABEL_MAP[pred_class],
            "confidence": round(confidence, 4),
            "probabilities": {
                "Negative": round(probs[0][0].item(), 4),
                "Positive": round(probs[0][1].item(), 4),
            },
        }

    def predict_batch(self, texts):
        """
        Predict sentiment for a list of texts.

        Args:
            texts: list of input strings

        Returns:
            list of prediction dicts
        """
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results
