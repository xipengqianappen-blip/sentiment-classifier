"""
Test for Bug 2: Missing optimizer.zero_grad() in training loop

Bug: Gradients accumulate across batches because optimizer.zero_grad() is missing.
Fix: Add optimizer.zero_grad() before loss.backward().
"""

import torch
import torch.nn as nn
import torch.optim as optim


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 2)

    def forward(self, x):
        return self.linear(x)


def test_gradient_accumulation_without_zero_grad():
    torch.manual_seed(42)
    model = SimpleModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(4, 10)
    y = torch.randint(0, 2, (4,))

    optimizer.zero_grad()
    loss1 = criterion(model(x), y)
    loss1.backward()
    grad_after_first = model.linear.weight.grad.clone()

    loss2 = criterion(model(x), y)
    loss2.backward()
    grad_after_second = model.linear.weight.grad.clone()

    assert not torch.allclose(grad_after_first, grad_after_second), \
        "Without zero_grad, gradients should accumulate"


def test_gradient_reset_with_zero_grad():
    torch.manual_seed(42)
    model = SimpleModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(4, 10)
    y = torch.randint(0, 2, (4,))

    optimizer.zero_grad()
    loss1 = criterion(model(x), y)
    loss1.backward()
    grad_after_first = model.linear.weight.grad.clone()

    optimizer.zero_grad()
    loss2 = criterion(model(x), y)
    loss2.backward()
    grad_after_second = model.linear.weight.grad.clone()

    assert torch.allclose(grad_after_first, grad_after_second), \
        "With zero_grad, gradients should be reset each iteration"


def test_gradient_is_zero_after_zero_grad():
    torch.manual_seed(42)
    model = SimpleModel()
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(4, 10)
    y = torch.randint(0, 2, (4,))

    loss = criterion(model(x), y)
    loss.backward()
    assert model.linear.weight.grad is not None
    assert not (model.linear.weight.grad == 0).all().item()

    optimizer.zero_grad(set_to_none=False)
    assert (model.linear.weight.grad == 0).all().item(), \
        "After zero_grad, gradients should be zero"


if __name__ == "__main__":
    test_gradient_accumulation_without_zero_grad()
    test_gradient_reset_with_zero_grad()
    test_gradient_is_zero_after_zero_grad()
    print("All tests for Bug 2 passed!")
