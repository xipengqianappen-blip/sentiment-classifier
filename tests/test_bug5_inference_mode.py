"""
Test for Bug 5: Missing model.eval() in inference

Bug: Model in training mode during inference causes inconsistent predictions due to Dropout.
Fix: Call model.eval() after loading the model.
"""

import torch
import torch.nn as nn


class ModelWithDropout(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(10, 2)

    def forward(self, x):
        x = self.dropout(x)
        return self.linear(x)


def test_predictions_inconsistent_in_train_mode():
    torch.manual_seed(42)
    model = ModelWithDropout(dropout=0.9)
    model.train()

    x = torch.ones(1, 10)

    predictions = []
    for _ in range(20):
        with torch.no_grad():
            out = model(x)
            pred = torch.argmax(out, dim=1).item()
        predictions.append(pred)

    unique_predictions = set(predictions)

    assert len(unique_predictions) > 1, \
        "In train mode with high dropout, predictions should vary"


def test_predictions_consistent_in_eval_mode():
    torch.manual_seed(42)
    model = ModelWithDropout(dropout=0.9)
    model.eval()

    x = torch.ones(1, 10)

    predictions = []
    for _ in range(20):
        with torch.no_grad():
            out = model(x)
            pred = torch.argmax(out, dim=1).item()
        predictions.append(pred)

    unique_predictions = set(predictions)

    assert len(unique_predictions) == 1, \
        "In eval mode, predictions should be consistent"


def test_confidence_inconsistent_in_train_mode():
    torch.manual_seed(42)
    model = ModelWithDropout(dropout=0.5)
    model.train()

    x = torch.ones(1, 10)

    confidences = []
    for _ in range(20):
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            confidence = probs.max().item()
        confidences.append(confidence)

    assert max(confidences) - min(confidences) > 0.01, \
        "In train mode, confidence should vary due to Dropout"


def test_confidence_consistent_in_eval_mode():
    torch.manual_seed(42)
    model = ModelWithDropout(dropout=0.5)
    model.eval()

    x = torch.ones(1, 10)

    confidences = []
    for _ in range(20):
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            confidence = probs.max().item()
        confidences.append(confidence)

    assert max(confidences) - min(confidences) < 1e-6, \
        "In eval mode, confidence should be consistent"


def test_model_state_persists():
    model = ModelWithDropout()

    model.eval()
    assert model.training is False

    for _ in range(5):
        with torch.no_grad():
            _ = model(torch.randn(1, 10))

    assert model.training is False, "Model should stay in eval mode"


if __name__ == "__main__":
    test_predictions_inconsistent_in_train_mode()
    test_predictions_consistent_in_eval_mode()
    test_confidence_inconsistent_in_train_mode()
    test_confidence_consistent_in_eval_mode()
    test_model_state_persists()
    print("All tests for Bug 5 passed!")
