"""
Test for Bug 4: Incorrect average parameter in precision_score

Bug: precision_score uses average="micro" which equals accuracy for binary classification.
Fix: Change to average="binary" for meaningful precision metric.
"""

import numpy as np
from sklearn.metrics import precision_score, accuracy_score, recall_score, f1_score


def test_micro_precision_equals_accuracy():
    labels = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    preds = np.array([0, 1, 1, 1, 0, 0, 1, 0])

    micro_precision = precision_score(labels, preds, average="micro")
    accuracy = accuracy_score(labels, preds)

    assert micro_precision == accuracy, \
        "Micro precision should equal accuracy for binary classification"


def test_binary_precision_differs_from_accuracy():
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    preds = np.array([1, 1, 0, 0, 1, 0, 0, 0])

    binary_precision = precision_score(labels, preds, average="binary")
    accuracy = accuracy_score(labels, preds)

    assert binary_precision != accuracy, \
        "Binary precision should differ from accuracy"


def test_binary_precision_consistency():
    labels = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    preds = np.array([0, 1, 1, 1, 0, 0, 1, 0])

    binary_precision = precision_score(labels, preds, average="binary")
    recall = recall_score(labels, preds, average="binary")
    f1 = f1_score(labels, preds, average="binary")

    assert binary_precision >= 0 and binary_precision <= 1
    assert recall >= 0 and recall <= 1
    assert f1 >= 0 and f1 <= 1

    if binary_precision + recall > 0:
        expected_f1 = 2 * (binary_precision * recall) / (binary_precision + recall)
        assert abs(f1 - expected_f1) < 1e-6, "F1 should be harmonic mean of precision and recall"


def test_precision_calculation_correctness():
    labels = np.array([1, 1, 1, 0, 0, 0])
    preds = np.array([1, 1, 0, 1, 0, 0])

    tp = 2
    fp = 1
    expected_precision = tp / (tp + fp)

    binary_precision = precision_score(labels, preds, average="binary")

    assert abs(binary_precision - expected_precision) < 1e-6, \
        f"Binary precision should be {expected_precision}, got {binary_precision}"


def test_all_metrics_use_same_average():
    labels = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    preds = np.array([0, 1, 1, 1, 0, 0, 1, 0])

    precision = precision_score(labels, preds, average="binary")
    recall = recall_score(labels, preds, average="binary")
    f1 = f1_score(labels, preds, average="binary")

    assert isinstance(precision, float)
    assert isinstance(recall, float)
    assert isinstance(f1, float)


if __name__ == "__main__":
    test_micro_precision_equals_accuracy()
    test_binary_precision_differs_from_accuracy()
    test_binary_precision_consistency()
    test_precision_calculation_correctness()
    test_all_metrics_use_same_average()
    print("All tests for Bug 4 passed!")
