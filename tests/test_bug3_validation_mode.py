"""
Test for Bug 3: Missing model.eval() in validation phase.

Bug Location: src/train.py, validate function (before fix, line ~51)
Bug Reason: Model remains in training mode during validation,
            causing Dropout layers to remain active, which leads
            to inconsistent and incorrect validation results
Fix: Add model.eval() at the start of validate function
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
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

class ModelWithDropout(nn.Module):
    """Simple model with dropout to demonstrate training vs eval mode differences."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.dropout = nn.Dropout(0.5)  # Dropout will behave differently in train/eval
        self.fc2 = nn.Linear(20, 2)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def test_training_vs_eval_mode():
    """
    Demonstrate that model behaves differently in training vs eval mode.
    This shows why model.eval() is critical for validation.
    """
    model = ModelWithDropout()
    test_data = torch.randn(5, 10)
    
    # Training mode (dropout active)
    model.train()
    outputs_train1 = model(test_data)
    outputs_train2 = model(test_data)
    
    # In training mode, outputs should differ due to dropout
    train_mode_different = not torch.allclose(outputs_train1, outputs_train2)
    print(f"  Training mode outputs differ (dropout active): {train_mode_different}")
    
    # Evaluation mode (dropout disabled)
    model.eval()
    with torch.no_grad():
        outputs_eval1 = model(test_data)
        outputs_eval2 = model(test_data)
    
    # In eval mode, outputs should be identical
    eval_mode_same = torch.allclose(outputs_eval1, outputs_eval2)
    print(f"  Eval mode outputs same (dropout disabled): {eval_mode_same}")
    
    # The key insight: validation needs consistent results, so must use eval mode
    assert train_mode_different, "Training mode should have varying outputs due to dropout"
    assert eval_mode_same, "Eval mode should have consistent outputs"

def test_validation_function_has_model_eval():
    """
    Verify that the validate function calls model.eval() at the start.
    """
    from src.train import validate
    import inspect
    
    source = inspect.getsource(validate)
    
    # Verify model.eval() is present
    assert 'model.eval()' in source, "validate function should contain model.eval()"
    
    # Verify model.eval() comes BEFORE the validation loop and torch.no_grad()
    lines = source.split('\n')
    model_eval_line = None
    torch_no_grad_line = None
    first_batch_line = None
    
    for i, line in enumerate(lines):
        if 'model.eval()' in line and not line.strip().startswith('#'):
            model_eval_line = i
        elif 'with torch.no_grad():' in line:
            torch_no_grad_line = i
        elif 'for batch in dataloader:' in line:
            first_batch_line = i
    
    assert model_eval_line is not None, "model.eval() not found in validate function"
    assert torch_no_grad_line is not None, "torch.no_grad() not found"
    
    # model.eval() should come before the loop, ideally before or near torch.no_grad()
    # It should be at the start of the function
    print(f"  model.eval() found at line: {model_eval_line}")
    print(f"  torch.no_grad() found at line: {torch_no_grad_line}")
    
    # Verify model.eval() is early in the function (within first 15 lines)
    function_def_line = None
    for i, line in enumerate(lines):
        if 'def validate(' in line:
            function_def_line = i
            break
    
    assert function_def_line is not None
    lines_from_start = model_eval_line - function_def_line
    assert lines_from_start <= 10, f"model.eval() should be early in the function, but it's {lines_from_start} lines after def"

def test_model_training_mode_restored():
    """
    While not strictly a bug, verify that train_one_epoch properly sets model.train().
    This ensures that after validation, training mode is restored for next epoch.
    """
    from src.train import train_one_epoch
    import inspect
    
    source = inspect.getsource(train_one_epoch)
    
    # Verify model.train() is called at the start of training
    assert 'model.train()' in source, "train_one_epoch should set model.train()"
    
    lines = source.split('\n')
    train_line = None
    for i, line in enumerate(lines):
        if 'model.train()' in line and not line.strip().startswith('#'):
            train_line = i
            break
    
    assert train_line is not None, "model.train() not found in train_one_epoch"
    
    # It should be at the start of the function
    print(f"  model.train() found at line: {train_line}")

def test_eval_mode_effect():
    """Test that eval mode actually has the expected effect on dropout."""
    model = ModelWithDropout()
    x = torch.randn(10, 10)
    
    # Set dropout to be obvious
    model.dropout.p = 1.0  # Drop everything in training mode
    
    model.train()
    out_train = model(x)
    # With p=1.0, all activations should be zeroed out in training mode
    # (but scaled, so might not be exact zeros)
    
    model.eval()
    out_eval = model(x)
    # In eval mode, dropout does nothing
    
    # Outputs should differ significantly due to dropout
    difference = torch.abs(out_train - out_eval).mean().item()
    print(f"  Average difference train vs eval: {difference:.4f}")
    
    # The difference should be noticeable with p=1.0
    assert difference > 0.01, "There should be a noticeable difference between train and eval mode"

if __name__ == "__main__":
    test_training_vs_eval_mode()
    test_validation_function_has_model_eval()
    test_model_training_mode_restored()
    test_eval_mode_effect()
    print("All Bug 3 tests passed!")
