"""
Test for Bug 4: Inconsistent evaluation metric averaging parameters.

Bug Location: src/evaluate.py, line ~70 (before fix)
Bug Reason: precision uses average="micro" while recall and f1 use average="binary",
            which makes the metrics inconsistent and incomparable, especially
            problematic for imbalanced datasets
Fix: Change precision to use average="binary" to match recall and f1
"""

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

def test_binary_vs_micro_precision():
    """
    Demonstrate the difference between 'binary' and 'micro' averaging.
    """
    # Test with imbalanced data to show the difference
    labels =      [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]  # 10 negatives, 2 positives
    predictions = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]  # 1 false positive, 2 true positives
    
    print("  Test case: Imbalanced data (10 negatives, 2 positives)")
    print(f"  True labels:      {labels}")
    print(f"  Predictions:      {predictions}")
    
    # Binary averaging (only considers positive class, default for binary classification)
    precision_binary = precision_score(labels, predictions, average="binary")
    recall_binary = recall_score(labels, predictions, average="binary")
    f1_binary = f1_score(labels, predictions, average="binary")
    
    # Micro averaging (considers all classes equally, global calculation)
    precision_micro = precision_score(labels, predictions, average="micro")
    recall_micro = recall_score(labels, predictions, average="micro")
    f1_micro = f1_score(labels, predictions, average="micro")
    
    print(f"\n  Binary averaging (for positive class):")
    print(f"    Precision: {precision_binary:.4f}")  # TP/(TP+FP) = 2/(2+1) = 0.6667
    print(f"    Recall:    {recall_binary:.4f}")     # TP/(TP+FN) = 2/(2+0) = 1.0
    print(f"    F1:        {f1_binary:.4f}")         # 2 * (0.6667 * 1) / (0.6667 + 1) = 0.8
    
    print(f"\n  Micro averaging (global):")
    print(f"    Precision: {precision_micro:.4f}")
    print(f"    Recall:    {recall_micro:.4f}")
    print(f"    F1:        {f1_micro:.4f}")
    
    # The key issue: In the buggy code, precision uses micro while recall/f1 use binary
    # This makes precision incomparable to recall and F1
    print(f"\n  Bug scenario: Using mixed averaging:")
    print(f"    Precision (micro):  {precision_micro:.4f}")
    print(f"    Recall (binary):    {recall_binary:.4f}")
    print(f"    F1 (binary):        {f1_binary:.4f}")
    print(f"    -> INCONSISTENT: Precision is not comparable to Recall/F1!")
    
    # In binary classification, binary averaging is standard for positive class metrics
    # This is what recall and f1 were using, so precision should match.

def test_precision_recall_f1_consistency():
    """
    Test that precision, recall, and f1 all use the same averaging.
    This ensures metrics are comparable.
    """
    from src.evaluate import evaluate_model
    import inspect
    
    source = inspect.getsource(evaluate_model)
    
    # After fix, all three should use average="binary"
    # Check for binary vs micro
    
    # Find all average parameters
    import re
    
    # Pattern to find 'average="..."' patterns
    precision_match = re.search(r'precision_score\([^)]*average\s*=\s*["\'](\w+)["\']', source)
    recall_match = re.search(r'recall_score\([^)]*average\s*=\s*["\'](\w+)["\']', source)
    f1_match = re.search(r'f1_score\([^)]*average\s*=\s*["\'](\w+)["\']', source)
    
    assert precision_match is not None, "Could not find precision_score with average parameter"
    assert recall_match is not None, "Could not find recall_score with average parameter"
    assert f1_match is not None, "Could not find f1_score with average parameter"
    
    precision_average = precision_match.group(1)
    recall_average = recall_match.group(1)
    f1_average = f1_match.group(1)
    
    print(f"  Found average parameters:")
    print(f"    precision: {precision_average}")
    print(f"    recall:    {recall_average}")
    print(f"    f1:        {f1_average}")
    
    # The fix ensures precision uses "binary" like recall and f1
    assert precision_average == recall_average == f1_average, \
        f"All metrics should use the same averaging. " \
        f"Got precision='{precision_average}', recall='{recall_average}', f1='{f1_average}'"
    
    # For binary classification (IMDB is binary sentiment), "binary" is appropriate
    # Alternatively, they could all use "micro", but they need to be consistent
    assert precision_average in ['binary', 'micro'], \
        f"Averaging should be 'binary' or 'micro', got '{precision_average}'"
    
    # Verify precision is NOT using 'micro' while others use 'binary' (this was the bug)
    if precision_average == 'micro':
        assert recall_average == 'micro' and f1_average == 'micro', \
            "If precision uses micro, recall and f1 must also use micro"

def test_metric_calculation_makes_sense():
    """
    Test that metric calculations produce expected results with known inputs.
    """
    # Perfect predictions
    labels_perfect =      [0, 0, 1, 1, 0, 1, 0, 1]
    predictions_perfect = [0, 0, 1, 1, 0, 1, 0, 1]
    
    precision_perfect = precision_score(labels_perfect, predictions_perfect, average="binary")
    recall_perfect = recall_score(labels_perfect, predictions_perfect, average="binary")
    f1_perfect = f1_score(labels_perfect, predictions_perfect, average="binary")
    
    print(f"\n  Perfect predictions:")
    print(f"    Precision: {precision_perfect:.4f}")
    print(f"    Recall:    {recall_perfect:.4f}")
    print(f"    F1:        {f1_perfect:.4f}")
    
    # All should be 1.0 for perfect predictions
    assert np.isclose(precision_perfect, 1.0)
    assert np.isclose(recall_perfect, 1.0)
    assert np.isclose(f1_perfect, 1.0)
    
    # All wrong (on positive class)
    labels_wrong =    [1, 1, 1, 0, 0, 0]
    predicts_wrong =  [0, 0, 0, 1, 1, 1]
    
    precision_wrong = precision_score(labels_wrong, predicts_wrong, average="binary")
    recall_wrong = recall_score(labels_wrong, predicts_wrong, average="binary")
    f1_wrong = f1_score(labels_wrong, predicts_wrong, average="binary")
    
    print(f"\n  Wrong positive class predictions:")
    print(f"    Precision: {precision_wrong:.4f}")
    print(f"    Recall:    {recall_wrong:.4f}")
    print(f"    F1:        {f1_wrong:.4f}")
    
    # True positives = 0, so precision and recall for positive class should be 0
    # (Note: sklearn might return 0 or warn about division by zero)

def test_compute_predictions():
    """
    Verify compute_predictions function structure.
    """
    from src.evaluate import compute_predictions
    import inspect
    
    source = inspect.getsource(compute_predictions)
    
    # Should call model.eval()
    assert 'model.eval()' in source, "compute_predictions should set model to eval mode"
    
    # Should use torch.no_grad()
    assert 'with torch.no_grad():' in source, "compute_predictions should use no_grad"

if __name__ == "__main__":
    test_binary_vs_micro_precision()
    test_precision_recall_f1_consistency()
    test_metric_calculation_makes_sense()
    test_compute_predictions()
    print("\nAll Bug 4 tests passed!")
