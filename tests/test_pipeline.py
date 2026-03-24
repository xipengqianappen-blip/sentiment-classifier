"""
Unit tests for sentiment classifier pipeline.
"""

import pytest
import torch
import numpy as np
from unittest.mock import MagicMock
from src.model import SentimentClassifier, get_device
from src.evaluate import evaluate_model


class TestModel:
    """Tests for the SentimentClassifier model."""

    def test_model_output_shape(self):
        """Test that model produces correct output shape."""
        model = SentimentClassifier(model_name="distilbert-base-uncased")
        model.eval()

        batch_size = 4
        seq_len = 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

        with torch.no_grad():
            logits = model(input_ids, attention_mask)

        assert logits.shape == (batch_size, 2), f"Expected (4, 2), got {logits.shape}"

    def test_model_produces_probabilities(self):
        """Test that softmax of logits sums to 1."""
        model = SentimentClassifier(model_name="distilbert-base-uncased")
        model.eval()

        input_ids = torch.randint(0, 1000, (1, 16))
        attention_mask = torch.ones(1, 16, dtype=torch.long)

        with torch.no_grad():
            logits = model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)

        prob_sum = probs.sum().item()
        assert abs(prob_sum - 1.0) < 1e-5, f"Probs sum to {prob_sum}, expected 1.0"

    def test_device_selection(self):
        """Test that device selection returns a valid device."""
        device = get_device()
        assert device.type in ("cpu", "mps", "cuda")


class TestEvaluation:
    """Tests for evaluation metrics."""

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        # Create a mock model that returns perfect predictions
        model = MagicMock()
        labels = [0, 0, 1, 1]
        logits = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])

        preds = torch.argmax(logits, dim=1).numpy()
        labels_np = np.array(labels)

        from sklearn.metrics import accuracy_score

        acc = accuracy_score(labels_np, preds)
        assert acc == 1.0

    def test_half_correct_predictions(self):
        """Test metrics with 50% accuracy."""
        preds = np.array([0, 0, 0, 0])
        labels = np.array([0, 0, 1, 1])

        from sklearn.metrics import accuracy_score

        acc = accuracy_score(labels, preds)
        assert acc == 0.5
