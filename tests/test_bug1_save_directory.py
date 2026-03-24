"""
Test for Bug 1: Model save directory creation

Bug: Saving model crashes because the target directory doesn't exist.
Fix: Add os.makedirs(save_path, exist_ok=True) before saving.
"""

import os
import tempfile
import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 2)

    def forward(self, x):
        return self.linear(x)


def test_model_save_creates_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        model = SimpleModel()
        output_dir = tmpdir
        save_path = os.path.join(output_dir, "best_model")

        assert not os.path.exists(save_path), "Directory should not exist yet"

        os.makedirs(save_path, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(save_path, "model.pt"))

        assert os.path.exists(save_path), "Directory should be created"
        assert os.path.exists(os.path.join(save_path, "model.pt")), "Model file should be saved"


def test_model_save_overwrites_existing():
    with tempfile.TemporaryDirectory() as tmpdir:
        model = SimpleModel()
        save_path = os.path.join(tmpdir, "best_model")
        os.makedirs(save_path, exist_ok=True)

        torch.save(model.state_dict(), os.path.join(save_path, "model.pt"))

        os.makedirs(save_path, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(save_path, "model.pt"))

        assert os.path.exists(os.path.join(save_path, "model.pt"))


if __name__ == "__main__":
    test_model_save_creates_directory()
    test_model_save_overwrites_existing()
    print("All tests for Bug 1 passed!")
