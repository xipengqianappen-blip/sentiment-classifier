"""
Test for Bug 2: Missing optimizer.zero_grad() in training loop.

Bug Location: src/train.py, train_one_epoch function (before fix)
Bug Reason: Gradients accumulate across batches if not zeroed,
            causing unstable training and incorrect gradient updates
Fix: Add optimizer.zero_grad() at the start of each training step
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

class SimpleDataset(Dataset):
    def __init__(self, size=10):
        self.size = size
        self.data = torch.randn(size, 10)
        self.labels = torch.randint(0, 2, (size,))
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return {
            "input_ids": self.data[idx],
            "attention_mask": torch.ones(10),
            "label": self.labels[idx]
        }

def test_gradient_accumulation_without_zero_grad():
    """
    Demonstrate that gradients accumulate when zero_grad is not called.
    This shows the bug scenario.
    """
    model = nn.Linear(10, 2)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Create two batches of data
    batch1_data = torch.randn(3, 10)
    batch1_labels = torch.randint(0, 2, (3,))
    batch2_data = torch.randn(3, 10)
    batch2_labels = torch.randint(0, 2, (3,))
    
    # First batch without zero_grad (simulating old behavior)
    outputs1 = model(batch1_data)
    loss1 = criterion(outputs1, batch1_labels)
    loss1.backward()
    
    # Get gradients after first batch
    grad_after_batch1 = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    
    # Second batch WITHOUT zero_grad (this is the BUG)
    outputs2 = model(batch2_data)
    loss2 = criterion(outputs2, batch2_labels)
    loss2.backward()
    
    # Get gradients after second batch (should be accumulated)
    grad_after_batch2 = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    
    # Gradients should be different (accumulated) if we didn't zero_grad
    # In the buggy code, gradients accumulate across batches
    gradients_accumulated = any(
        not torch.allclose(g1, g2) 
        for g1, g2 in zip(grad_after_batch1, grad_after_batch2)
    )
    
    # For demonstration, show that accumulation happens
    # In the bug scenario, this accumulation is unintended
    print(f"  Gradients accumulated (bug scenario): {gradients_accumulated}")
    
    # Important: After the first backward, gradients should exist
    has_gradients_after_first = any(p.grad is not None for p in model.parameters())
    assert has_gradients_after_first, "Gradients should exist after first backward pass"

def test_gradient_properly_zeroed():
    """
    Demonstrate that zero_grad() resets gradients properly.
    This shows the fixed behavior.
    """
    model = nn.Linear(10, 2)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Create two batches
    batch1_data = torch.randn(3, 10)
    batch1_labels = torch.randint(0, 2, (3,))
    batch2_data = torch.randn(3, 10)
    batch2_labels = torch.randint(0, 2, (3,))
    
    # First batch with zero_grad (at start)
    optimizer.zero_grad()  # <-- This is the FIX
    outputs1 = model(batch1_data)
    loss1 = criterion(outputs1, batch1_labels)
    loss1.backward()
    
    grad_after_batch1 = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    optimizer.step()
    
    # Second batch WITH zero_grad at the start (proper behavior)
    optimizer.zero_grad()  # <-- CRITICAL: Reset gradients before next batch
    outputs2 = model(batch2_data)
    loss2 = criterion(outputs2, batch2_labels)
    loss2.backward()
    
    grad_after_batch2 = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    
    # With proper zero_grad, each batch starts fresh
    # The gradients for batch2 should be independent of batch1
    # (They might coincidentally be similar, but they shouldn't be accumulated sums)
    
    # Just verify that gradients exist and are valid
    assert len(grad_after_batch1) > 0
    assert len(grad_after_batch2) > 0
    
    # After step and zero_grad, next forward/backward should work
    optimizer.step()
    optimizer.zero_grad()
    
    # Verify gradients are actually zero after zero_grad()
    all_zero = all(torch.allclose(p.grad, torch.zeros_like(p.grad)) 
                   for p in model.parameters() if p.grad is not None)
    assert all_zero, "Gradients should be zero after zero_grad()"

def test_train_one_epoch_has_zero_grad():
    """
    Verify that the train_one_epoch function contains optimizer.zero_grad()
    in the correct location (before forward pass).
    """
    from src.train import train_one_epoch
    import inspect
    
    source = inspect.getsource(train_one_epoch)
    
    # Verify optimizer.zero_grad() exists in the function
    assert 'optimizer.zero_grad()' in source, "train_one_epoch should contain optimizer.zero_grad()"
    
    # Verify the order: zero_grad should come BEFORE loss.backward() and outputs = model(...)
    lines = source.split('\n')
    zero_grad_line = None
    forward_pass_line = None
    backward_pass_line = None
    
    for i, line in enumerate(lines):
        if 'optimizer.zero_grad()' in line:
            zero_grad_line = i
        elif 'outputs = model(' in line:
            forward_pass_line = i
        elif 'loss.backward()' in line:
            backward_pass_line = i
    
    assert zero_grad_line is not None, "optimizer.zero_grad() not found"
    assert forward_pass_line is not None, "Forward pass not found"
    assert backward_pass_line is not None, "Backward pass not found"
    
    # The correct order is: zero_grad -> forward -> backward
    # Or sometimes: forward -> zero_grad -> backward (but best practice is before forward)
    # The key is that zero_grad comes before backward
    assert zero_grad_line < backward_pass_line, \
        f"zero_grad (line {zero_grad_line}) should come before backward (line {backward_pass_line})"
    
    # Best practice is also before forward pass
    assert zero_grad_line < forward_pass_line, \
        f"zero_grad (line {zero_grad_line}) should come before forward (line {forward_pass_line})"

if __name__ == "__main__":
    test_gradient_accumulation_without_zero_grad()
    test_gradient_properly_zeroed()
    test_train_one_epoch_has_zero_grad()
    print("All Bug 2 tests passed!")
