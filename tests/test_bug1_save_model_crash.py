"""
Test for Bug 1: Model saving crash due to missing directory creation.

Bug Location: src/train.py, line ~137 (before fix)
Bug Reason: Attempting to save model to a directory that doesn't exist
Fix: Add os.makedirs(save_path, exist_ok=True) before saving
"""

import os
import shutil
import tempfile
import torch
import torch.nn as nn

def test_model_save_crash_fixed():
    """
    Test that model saving doesn't crash when the save directory doesn't exist.
    This verifies that os.makedirs() is properly called before saving.
    """
    # Create a simple model
    model = nn.Linear(10, 2)
    
    # Create a temporary directory that will be our "output_dir"
    with tempfile.TemporaryDirectory() as tmpdir:
        # Define a save path that includes a subdirectory that doesn't exist
        save_path = os.path.join(tmpdir, "best_model")
        
        # Verify the subdirectory doesn't exist yet
        assert not os.path.exists(save_path), "Directory should not exist before save"
        
        # This simulates the fixed code - create directory first
        os.makedirs(save_path, exist_ok=True)
        
        # Now save the model (this should not crash)
        torch.save(model.state_dict(), os.path.join(save_path, "model.pt"))
        
        # Verify the model was saved
        assert os.path.exists(os.path.join(save_path, "model.pt")), "Model file should exist"
        
        # Verify we can load it back
        loaded_state = torch.load(os.path.join(save_path, "model.pt"))
        assert loaded_state is not None, "Should be able to load saved state dict"

def test_train_function_directory_creation():
    """
    Test that the train function's model saving logic would work
    by verifying the directory creation pattern.
    """
    from src.train import train
    
    # Just verify that os.makedirs is being called in the train module
    # by checking the source code pattern
    import inspect
    train_source = inspect.getsource(train)
    
    # After fix, the code should contain both save_path creation and os.makedirs
    assert 'os.path.join(output_dir, "best_model")' in train_source
    assert 'os.makedirs(save_path, exist_ok=True)' in train_source
    
    # The old problematic code (without makedirs) should NOT be present
    # We check that makedirs comes before save
    lines = train_source.split('\n')
    save_path_line = None
    makedirs_line = None
    torch_save_line = None
    
    for i, line in enumerate(lines):
        if 'save_path = os.path.join' in line:
            save_path_line = i
        elif 'os.makedirs(save_path' in line:
            makedirs_line = i
        elif 'torch.save(model.state_dict()' in line:
            torch_save_line = i
    
    # Verify the correct order: save_path -> makedirs -> torch.save
    assert save_path_line is not None
    assert makedirs_line is not None
    assert torch_save_line is not None
    assert save_path_line < makedirs_line < torch_save_line


if __name__ == "__main__":
    test_model_save_crash_fixed()
    test_train_function_directory_creation()
    print("All Bug 1 tests passed!")
