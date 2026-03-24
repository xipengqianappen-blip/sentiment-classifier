"""
测试问题3的修复：验证验证阶段模型处于eval模式
"""
import os
import sys
import torch
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.model import SentimentClassifier
from src.train import validate
from torch.utils.data import Dataset, DataLoader


class MockDataset(Dataset):
    """模拟数据集用于测试"""
    def __init__(self, size=10):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return {
            "input_ids": torch.randint(0, 1000, (128,)),
            "attention_mask": torch.ones(128),
            "label": torch.randint(0, 2, (1,)).item()
        }


class MockModel(SentimentClassifier):
    """模拟模型以跟踪eval模式调用"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_called = False
        self.forward_called_in_eval = False

    def eval(self):
        self.eval_called = True
        return super().eval()

    def forward(self, input_ids, attention_mask):
        if not self.training:
            self.forward_called_in_eval = True
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_output)
        return logits


def test_validate_calls_model_eval():
    """测试validate函数调用model.eval()"""
    model = MockModel(model_name="distilbert-base-uncased")
    device = torch.device("cpu")
    model = model.to(device)

    dataset = MockDataset(size=4)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss()

    # 确保模型处于训练模式
    model.train()
    assert model.training, "模型应该处于训练模式"

    # 运行验证
    val_loss, val_accuracy = validate(model, dataloader, device, criterion)

    # 验证model.eval()被调用
    assert model.eval_called, "validate应该调用model.eval()"
    assert not model.training, "验证后模型应该处于eval模式"
    assert model.forward_called_in_eval, "前向传播应该在eval模式下进行"

    print("✓ 测试通过：validate正确调用了model.eval()")


def test_dropout_behavior_in_eval_mode():
    """测试验证阶段Dropout层的行为"""
    model = SentimentClassifier(model_name="distilbert-base-uncased")
    device = torch.device("cpu")
    model = model.to(device)

    # 创建固定输入
    input_ids = torch.randint(0, 1000, (2, 128))
    attention_mask = torch.ones(2, 128)

    # 在训练模式下多次前向传播（结果应该不同，因为dropout）
    model.train()
    outputs_train = []
    for _ in range(5):
        with torch.no_grad():
            out = model(input_ids, attention_mask)
        outputs_train.append(out.clone())

    # 检查训练模式下输出是否不同（由于dropout）
    train_outputs_different = False
    for i in range(1, len(outputs_train)):
        if not torch.allclose(outputs_train[0], outputs_train[i]):
            train_outputs_different = True
            break

    # 在eval模式下多次前向传播（结果应该相同）
    model.eval()
    outputs_eval = []
    for _ in range(5):
        with torch.no_grad():
            out = model(input_ids, attention_mask)
        outputs_eval.append(out.clone())

    # 检查eval模式下输出是否相同
    eval_outputs_same = True
    for i in range(1, len(outputs_eval)):
        if not torch.allclose(outputs_eval[0], outputs_eval[i]):
            eval_outputs_same = False
            break

    print(f"  训练模式输出不同: {train_outputs_different}")
    print(f"  Eval模式输出相同: {eval_outputs_same}")

    # 注意：由于dropout的随机性，训练模式输出可能相同也可能不同
    # 但eval模式输出必须相同
    assert eval_outputs_same, "Eval模式下多次前向传播应该产生相同结果"

    print("✓ 测试通过：eval模式下模型输出稳定")


def test_validate_consistency():
    """测试验证函数多次运行结果一致（使用固定数据）"""
    model = SentimentClassifier(model_name="distilbert-base-uncased")
    device = torch.device("cpu")
    model = model.to(device)

    # 使用固定种子创建确定性数据集
    torch.manual_seed(42)
    np.random.seed(42)

    class FixedMockDataset(Dataset):
        """固定数据集以确保结果可复现"""
        def __init__(self, size=8):
            self.size = size
            torch.manual_seed(42)
            self.data = [
                {
                    "input_ids": torch.randint(0, 1000, (128,)),
                    "attention_mask": torch.ones(128),
                    "label": i % 2
                }
                for i in range(size)
            ]

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            return self.data[idx]

    dataset = FixedMockDataset(size=8)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss()

    # 多次运行验证
    results = []
    for _ in range(3):
        # 每次验证前将模型设为训练模式，验证validate会正确切换到eval模式
        model.train()
        val_loss, val_accuracy = validate(model, dataloader, device, criterion)
        results.append((val_loss, val_accuracy))

    # 检查结果是否一致（使用更宽松的阈值，因为模型权重可能有小差异）
    for i in range(1, len(results)):
        assert abs(results[0][0] - results[i][0]) < 1e-5, f"验证损失应该一致，但得到{results[0][0]} vs {results[i][0]}"
        assert abs(results[0][1] - results[i][1]) < 1e-6, "验证准确率应该一致"

    print(f"  三次验证结果: {results}")
    print("✓ 测试通过：多次验证结果一致")


if __name__ == "__main__":
    test_validate_calls_model_eval()
    test_dropout_behavior_in_eval_mode()
    test_validate_consistency()
    print("\n所有测试通过！")
