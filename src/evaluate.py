"""
Evaluation metrics for sentiment classifier.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from torch.utils.data import DataLoader


def compute_predictions(model, dataset, device, batch_size=32):
    """
    Run model inference on a dataset and collect predictions.

    Args:
        model: trained SentimentClassifier
        dataset: evaluation Dataset
        device: torch device
        batch_size: batch size for inference

    Returns:
        all_preds: numpy array of predicted labels
        all_labels: numpy array of true labels
    """
    model.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"]

            outputs = model(input_ids, attention_mask)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def evaluate_model(model, dataset, device, batch_size=32):
    """
    Compute full evaluation metrics.

    Args:
        model: trained SentimentClassifier
        dataset: evaluation Dataset
        device: torch device
        batch_size: batch size

    Returns:
        metrics: dict with accuracy, precision, recall, f1, confusion_matrix
    """
    preds, labels = compute_predictions(model, dataset, device, batch_size)

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="binary"),
        "recall": recall_score(labels, preds, average="binary"),
        "f1": f1_score(labels, preds, average="binary"),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }

    return metrics


def print_evaluation_report(metrics, label_names=None):
    """
    Pretty-print evaluation results.

    Args:
        metrics: dict from evaluate_model()
        label_names: list of class names
    """
    if label_names is None:
        label_names = ["Negative", "Positive"]

    print("\n" + "=" * 50)
    print("EVALUATION REPORT")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print()

    cm = np.array(metrics["confusion_matrix"])
    print("Confusion Matrix:")
    print(f"{'':>12} {'Pred Neg':>10} {'Pred Pos':>10}")
    for i, name in enumerate(label_names):
        print(f"{name:>12} {cm[i][0]:>10d} {cm[i][1]:>10d}")
    print("=" * 50)
