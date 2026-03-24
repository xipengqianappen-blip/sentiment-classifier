"""
Model definition for sentiment classification.
"""

import torch
import torch.nn as nn
from transformers import AutoModel


class SentimentClassifier(nn.Module):
    """
    DistilBERT-based binary sentiment classifier.

    Architecture:
        DistilBERT encoder -> Dropout -> Linear (768 -> 256) -> ReLU
        -> Dropout -> Linear (256 -> num_classes)
    """

    def __init__(self, model_name="distilbert-base-uncased", num_classes=2, dropout=0.3):
        super(SentimentClassifier, self).__init__()

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        """
        Forward pass.

        Args:
            input_ids: Token IDs, shape (batch_size, seq_len)
            attention_mask: Attention mask, shape (batch_size, seq_len)

        Returns:
            logits: Raw predictions, shape (batch_size, num_classes)
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # Use [CLS] token representation (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(cls_output)
        return logits


def get_device():
    """Select the best available device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def build_model(config):
    """
    Build model and move to device.

    Args:
        config: dict with 'model_name' key

    Returns:
        model, device
    """
    device = get_device()
    model = SentimentClassifier(model_name=config["model_name"])
    model = model.to(device)
    return model, device
