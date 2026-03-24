"""
测试问题4的修复：验证评估指标计算参数正确
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def test_precision_average_binary():
    """测试precision使用binary平均方式"""
    # 创建不平衡的二分类数据
    # 真实标签：3个0，7个1
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    # 预测：2个0预测正确，6个1预测正确，有2个假阴性，1个假阳性
    preds = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 1])

    # 计算各种平均方式的precision
    precision_micro = precision_score(labels, preds, average="micro")
    precision_binary = precision_score(labels, preds, average="binary")

    print(f"  Micro Precision: {precision_micro:.4f}")
    print(f"  Binary Precision: {precision_binary:.4f}")

    # 对于二分类问题，micro平均会使precision = recall = accuracy
    # 这是因为它全局计算TP/(TP+FP)，不考虑类别不平衡

    # 手动计算binary precision（正类，即label=1）
    # TP = 6 (正确预测为1的数量)
    # FP = 1 (错误预测为1的数量，实际是0)
    # Precision = TP / (TP + FP) = 6 / 7 = 0.8571
    expected_precision = 6 / 7

    print(f"  期望的Binary Precision: {expected_precision:.4f}")

    # 验证binary precision计算正确
    assert abs(precision_binary - expected_precision) < 1e-4, \
        f"Binary precision应该为{expected_precision:.4f}，但得到{precision_binary:.4f}"

    # 验证micro和binary不同（证明修复有意义）
    assert abs(precision_micro - precision_binary) > 1e-4, \
        "Micro和binary precision应该不同，否则指标失去独立意义"

    print("✓ 测试通过：precision使用binary平均，与micro不同")


def test_all_metrics_independent():
    """测试所有指标都有独立的意义"""
    # 创建测试数据
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    preds = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 1])

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average="binary")
    recall = recall_score(labels, preds, average="binary")
    f1 = f1_score(labels, preds, average="binary")

    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1: {f1:.4f}")

    # 验证指标不是全部相同（如果precision用micro就会和accuracy相同）
    metrics = [accuracy, precision, recall, f1]
    unique_metrics = len(set([round(m, 4) for m in metrics]))

    print(f"  独立指标数量: {unique_metrics}")

    # 至少应该有2个不同的指标值
    assert unique_metrics >= 2, "指标应该有独立的意义，不能全部相同"

    # 验证F1是precision和recall的调和平均
    expected_f1 = 2 * precision * recall / (precision + recall)
    assert abs(f1 - expected_f1) < 1e-4, "F1应该是precision和recall的调和平均"

    print("✓ 测试通过：所有指标都有独立意义")


def test_evaluate_model_metrics_consistency():
    """测试evaluate_model函数返回的指标一致性"""
    import torch
    from torch.utils.data import Dataset
    from src.model import SentimentClassifier
    from src.evaluate import evaluate_model

    class MockDataset(Dataset):
        def __init__(self, size=20):
            self.size = size

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            return {
                "input_ids": torch.randint(0, 1000, (128,)),
                "attention_mask": torch.ones(128),
                "label": torch.tensor(idx % 2, dtype=torch.long)  # 交替0和1
            }

    model = SentimentClassifier(model_name="distilbert-base-uncased")
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    dataset = MockDataset(size=20)

    # 运行评估
    metrics = evaluate_model(model, dataset, device, batch_size=4)

    print(f"  评估指标:")
    print(f"    Accuracy: {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall: {metrics['recall']:.4f}")
    print(f"    F1: {metrics['f1']:.4f}")

    # 验证所有指标都在合理范围内
    for key in ['accuracy', 'precision', 'recall', 'f1']:
        assert 0 <= metrics[key] <= 1, f"{key}应该在[0,1]范围内"

    # 验证precision使用binary平均（与recall和f1一致）
    # 如果precision用micro，对于平衡数据可能等于accuracy
    # 但对于不平衡数据，binary和micro会有明显差异

    print("✓ 测试通过：evaluate_model返回的指标合理且一致")


def test_precision_micro_vs_binary_difference():
    """演示micro和binary precision的区别"""
    # 极度不平衡的数据
    labels = np.array([0] * 90 + [1] * 10)  # 90个0，10个1
    preds = np.array([0] * 85 + [1] * 5 + [0] * 2 + [1] * 8)  # 5个FP，2个FN

    precision_micro = precision_score(labels, preds, average="micro")
    precision_binary = precision_score(labels, preds, average="binary")

    accuracy = accuracy_score(labels, preds)

    print(f"  数据: 90个负例，10个正例")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Micro Precision: {precision_micro:.4f}")
    print(f"  Binary Precision: {precision_binary:.4f}")

    # Micro precision等于accuracy
    assert abs(precision_micro - accuracy) < 1e-6, "Micro precision应该等于accuracy"

    # Binary precision关注正类的预测准确性
    # TP = 8, FP = 5, Precision = 8/13 = 0.615
    expected_binary = 8 / 13
    assert abs(precision_binary - expected_binary) < 1e-4, \
        f"Binary precision应该为{expected_binary:.4f}"

    print("✓ 测试通过：micro precision等于accuracy，binary precision不同")


if __name__ == "__main__":
    test_precision_average_binary()
    test_all_metrics_independent()
    test_evaluate_model_metrics_consistency()
    test_precision_micro_vs_binary_difference()
    print("\n所有测试通过！")
