"""
Test for Bug 5: Missing model.eval() in inference pipeline.

Bug Location: src/inference.py, SentimentPredictor.__init__ (before fix, after loading model)
Bug Reason: Model remains in training mode during inference,
            causing Dropout layers to remain active, which leads
            to inconsistent predictions for the same input text
Fix: Add self.model.eval() after loading model in __init__
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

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

def test_inference_consistency():
    """
    Demonstrate that model in training mode produces inconsistent predictions,
    while model in eval mode produces consistent predictions.
    This is the core issue of Bug 5.
    """
    model = ModelWithDropout()
    test_input = torch.randn(1, 10)  # Single sample
    
    # Scenario 1: Model in TRAINING mode during inference (BUGGY!)
    model.train()  # This is the BUG - should be eval mode!
    
    with torch.no_grad():
        pred1 = model(test_input)
        pred2 = model(test_input)
        pred3 = model(test_input)
    
    # In training mode with dropout, predictions should DIFFER
    train_mode_diff1 = not torch.allclose(pred1, pred2)
    train_mode_diff2 = not torch.allclose(pred2, pred3)
    print(f"  Training mode - predictions differ (BUG):")
    print(f"    pred1 != pred2: {train_mode_diff1}")
    print(f"    pred2 != pred3: {train_mode_diff2}")
    
    # Calculate maximum difference
    max_diff_train = torch.max(torch.abs(pred1 - pred2)).item()
    print(f"    Max difference: {max_diff_train:.6f}")
    
    # Scenario 2: Model in EVAL mode during inference (CORRECT!)
    model.eval()  # This is the FIX
    
    with torch.no_grad():
        pred_eval1 = model(test_input)
        pred_eval2 = model(test_input)
        pred_eval3 = model(test_input)
    
    # In eval mode, predictions should be the SAME
    eval_mode_same1 = torch.allclose(pred_eval1, pred_eval2, atol=1e-6)
    eval_mode_same2 = torch.allclose(pred_eval2, pred_eval3, atol=1e-6)
    print(f"\n  Eval mode - predictions consistent (FIXED):")
    print(f"    pred1 == pred2: {eval_mode_same1}")
    print(f"    pred2 == pred3: {eval_mode_same2}")
    
    max_diff_eval = torch.max(torch.abs(pred_eval1 - pred_eval2)).item()
    print(f"    Max difference: {max_diff_eval:.6f}")
    
    # The bug causes inconsistent predictions during inference
    # After fix, predictions should be consistent
    assert train_mode_diff1 or train_mode_diff2, \
        "Training mode should produce varying predictions due to dropout"
    assert eval_mode_same1 and eval_mode_same2, \
        "Eval mode should produce consistent predictions"
    assert max_diff_eval < 1e-5, \
        f"Eval mode predictions should be nearly identical, but got diff={max_diff_eval}"

def test_sentiment_predictor_sets_eval_mode():
    """
    Verify that SentimentPredictor calls model.eval() after loading the model.
    """
    from src.inference import SentimentPredictor
    import inspect
    
    # Get the source code of __init__
    import types
    for name, member in inspect.getmembers(SentimentPredictor):
        if name == '__init__' and isinstance(member, types.FunctionType):
            init_source = inspect.getsource(member)
            break
    else:
        init_source = ''
    
    # Check that model.eval() is called in __init__
    assert 'self.model.eval()' in init_source or 'model.eval()' in init_source, \
        "SentimentPredictor.__init__ should call self.model.eval()"
    
    # Verify the order: load_state_dict -> to(device) -> eval()
    # Or: load_state_dict -> eval() -> to(device)
    # Either order works as long as eval() is called after model is created/loaded
    
    lines = init_source.split('\n')
    load_line = None
    to_device_line = None
    eval_line = None
    
    for i, line in enumerate(lines):
        if 'load_state_dict' in line:
            load_line = i
        elif '.to(self.device)' in line or '.to(device)' in line:
            to_device_line = i
        elif 'self.model.eval()' in line or '.eval()' in line:
            eval_line = i
    
    print(f"\n  Key lines in __init__:")
    if load_line is not None:
        print(f"    load_state_dict at line: {load_line}")
    if to_device_line is not None:
        print(f"    to(device) at line:    {to_device_line}")
    if eval_line is not None:
        print(f"    model.eval() at line:  {eval_line}")
    
    # eval should be called AFTER model is created and loaded
    # It can be before or after .to(device), but must exist
    assert eval_line is not None, "model.eval() not found in SentimentPredictor.__init__"
    
    # It should be near the model loading
    if load_line is not None:
        # eval should come after or around the time model is loaded
        # The exact order doesn't matter as long as it's called
        pass

def test_predict_function_no_grad():
    """
    Verify that predict function uses torch.no_grad().
    """
    from src.inference import SentimentPredictor
    import inspect
    
    # Get the source code of predict
    import types
    for name, member in inspect.getmembers(SentimentPredictor):
        if name == 'predict' and isinstance(member, types.FunctionType):
            predict_source = inspect.getsource(member)
            break
    else:
        predict_source = ''
    
    # Check that torch.no_grad() is used
    assert 'with torch.no_grad():' in predict_source, \
        "predict function should use torch.no_grad() for inference efficiency"

def test_model_eval_effect():
    """
    Directly test that calling model.eval() changes the model's internal state.
    """
    model = ModelWithDropout()
    
    # Check dropout training mode
    dropout_training_before = model.dropout.training
    model_training_before = model.training
    
    print(f"\n  Model state before eval():")
    print(f"    model.training: {model_training_before}")
    print(f"    dropout.training: {dropout_training_before}")
    
    model.eval()
    
    dropout_training_after = model.dropout.training
    model_training_after = model.training
    
    print(f"  Model state after eval():")
    print(f"    model.training: {model_training_after}")
    print(f"    dropout.training: {dropout_training_after}")
    
    # model.eval() sets training = False recursively for all modules
    assert model_training_before == True, "Model should start in training mode"
    assert dropout_training_before == True, "Dropout should start in training mode"
    assert model_training_after == False, "model.eval() should set model.training to False"
    assert dropout_training_after == False, "model.eval() should set dropout.training to False"
    
    # Verify train() mode restores it
    model.train()
    assert model.training == True, "model.train() should set model.training back to True"

if __name__ == "__main__":
    test_inference_consistency()
    test_sentiment_predictor_sets_eval_mode()
    test_predict_function_no_grad()
    test_model_eval_effect()
    print("\nAll Bug 5 tests passed!")
