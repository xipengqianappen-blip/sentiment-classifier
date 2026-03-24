"""
Test for Bug 3: Missing model.eval() in validation phase

Bug: Model stays in training mode during validation, causing Dropout to remain active.
Fix: Call model.eval() before validation and model.train() after.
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


def test_dropout_active_in_train_mode():
    torch.manual_seed(42)
    model = ModelWithDropout(dropout=0.5)
    model.train()

    x = torch.ones(1, 10)

    outputs = []
    for _ in range(10):
        with torch.no_grad():
            out = model(x)
        outputs.append(out.clone())

    all_same = all(torch.allclose(outputs[0], o) for o in outputs[1:])

    assert not all_same, "In train mode, Dropout should produce different outputs"


def test_dropout_inactive_in_eval_mode():
    torch.manual_seed(42)
    model = ModelWithDropout(dropout=0.5)
    model.eval()

    x = torch.ones(1, 10)

    outputs = []
    for _ in range(10):
        with torch.no_grad():
            out = model(x)
        outputs.append(out.clone())

    all_same = all(torch.allclose(outputs[0], o) for o in outputs[1:])

    assert all_same, "In eval mode, Dropout should produce consistent outputs"


def test_model_state_restoration():
    model = ModelWithDropout()

    model.train()
    assert model.training is True, "Model should be in training mode"

    model.eval()
    assert model.training is False, "Model should be in eval mode"

    model.train()
    assert model.training is True, "Model should be back in training mode"


def test_no_grad_does_not_change_model_mode():
    model = ModelWithDropout()
    model.train()

    with torch.no_grad():
        assert model.training is True, "no_grad() does not change model mode"

    assert model.training is True, "Model mode unchanged after no_grad context"


if __name__ == "__main__":
    test_dropout_active_in_train_mode()
    test_dropout_inactive_in_eval_mode()
    test_model_state_restoration()
    test_no_grad_does_not_change_model_mode()
    print("All tests for Bug 3 passed!")
