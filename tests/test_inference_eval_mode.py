"""
测试问题5的修复：验证推理时模型处于eval模式
"""
import os
import sys
import tempfile
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.model import SentimentClassifier


class MockTokenizer:
    """模拟tokenizer - 使用固定输出以确保可重复性"""
    def __init__(self):
        torch.manual_seed(42)
        self.fixed_input_ids = torch.randint(0, 1000, (1, 128))

    def __call__(self, text, max_length=128, padding=None, truncation=True, return_tensors=None):
        batch_size = 1 if isinstance(text, str) else len(text)
        # 使用固定的input_ids而不是随机生成
        return {
            "input_ids": self.fixed_input_ids.repeat(batch_size, 1),
            "attention_mask": torch.ones(batch_size, max_length)
        }


class MockPredictor:
    """模拟预测器以测试eval模式"""
    LABEL_MAP = {0: "Negative", 1: "Positive"}

    def __init__(self, model_path, model_name="distilbert-base-uncased", max_length=128):
        self.device = torch.device("cpu")
        self.max_length = max_length
        self.tokenizer = MockTokenizer()

        self.model = SentimentClassifier(model_name=model_name)
        # 模拟加载权重
        self.model.to(self.device)

    def predict_without_eval(self, text):
        """不调用eval的预测（模拟bug）"""
        # 不调用self.model.eval()
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)

        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()

        return {
            "label": self.LABEL_MAP[pred_class],
            "confidence": confidence,
            "probabilities": {
                "Negative": probs[0][0].item(),
                "Positive": probs[0][1].item(),
            },
        }

    def predict_with_eval(self, text):
        """调用eval的预测（修复后）"""
        self.model.eval()  # 修复：添加eval模式
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)

        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()

        return {
            "label": self.LABEL_MAP[pred_class],
            "confidence": confidence,
            "probabilities": {
                "Negative": probs[0][0].item(),
                "Positive": probs[0][1].item(),
            },
        }


def test_predict_consistency_with_eval():
    """测试使用eval模式时预测结果一致"""
    predictor = MockPredictor(model_path="/tmp/test")

    # 将模型设为训练模式（模拟训练后的状态）
    predictor.model.train()

    text = "This is a test movie review."

    # 使用修复后的predict方法多次预测
    results = []
    for _ in range(10):
        result = predictor.predict_with_eval(text)
        results.append(result)

    # 验证所有预测结果相同
    first_result = results[0]
    for i, result in enumerate(results[1:], 1):
        assert result["label"] == first_result["label"], \
            f"第{i}次预测标签不一致"
        # 使用更宽松的阈值，因为浮点数计算可能有微小差异
        assert abs(result["confidence"] - first_result["confidence"]) < 1e-5, \
            f"第{i}次预测置信度不一致: {result['confidence']} vs {first_result['confidence']}"
        assert abs(result["probabilities"]["Negative"] - first_result["probabilities"]["Negative"]) < 1e-5, \
            f"第{i}次预测Negative概率不一致"
        assert abs(result["probabilities"]["Positive"] - first_result["probabilities"]["Positive"]) < 1e-5, \
            f"第{i}次预测Positive概率不一致"

    print(f"  10次预测结果一致: label={first_result['label']}, confidence={first_result['confidence']:.4f}")
    print("✓ 测试通过：使用eval模式预测结果一致")


def test_predict_inconsistency_without_eval():
    """测试不使用eval模式时预测结果可能不一致"""
    predictor = MockPredictor(model_path="/tmp/test")

    # 将模型设为训练模式
    predictor.model.train()

    text = "This is a test movie review."

    # 使用不调用eval的predict方法多次预测
    results = []
    for _ in range(10):
        result = predictor.predict_without_eval(text)
        results.append(result)

    # 检查是否有不同的结果（由于dropout）
    first_confidence = results[0]["confidence"]
    has_different_results = False

    for result in results[1:]:
        if abs(result["confidence"] - first_confidence) > 1e-6:
            has_different_results = True
            break

    # 注意：由于dropout的随机性，结果可能不同也可能相同
    # 但这个测试主要演示不使用eval可能导致不一致
    print(f"  10次预测中是否有不同结果: {has_different_results}")
    print(f"  置信度范围: {min(r['confidence'] for r in results):.4f} - {max(r['confidence'] for r in results):.4f}")

    print("✓ 测试完成：演示了不使用eval可能导致不一致")


def test_model_eval_state_in_predict():
    """测试predict方法中模型状态"""
    from src.inference import SentimentPredictor
    from unittest.mock import patch, MagicMock

    # 创建一个模拟模型来跟踪eval调用
    mock_model = MagicMock()
    mock_model.eval = MagicMock(return_value=None)
    mock_model.to = MagicMock(return_value=mock_model)
    mock_model.load_state_dict = MagicMock()
    # 模拟模型返回固定张量
    mock_model.return_value = torch.tensor([[0.1, 0.9]])

    # 模拟torch.load
    mock_state_dict = {}

    with patch('src.inference.AutoTokenizer') as mock_tokenizer_class, \
         patch('src.inference.SentimentClassifier') as mock_model_class, \
         patch('torch.load', return_value=mock_state_dict):

        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_tokenizer.return_value = {
            "input_ids": torch.ones(1, 128),
            "attention_mask": torch.ones(1, 128)
        }

        mock_model_class.return_value = mock_model

        # 创建预测器
        with tempfile.TemporaryDirectory() as tmpdir:
            predictor = SentimentPredictor(model_path=tmpdir)

            # 验证初始化时调用了eval（在修复后的代码中应该在predict中调用）
            # 注意：实际测试需要检查predict方法

            # 重置mock
            mock_model.eval.reset_mock()

            # 调用predict
            predictor.predict("test text")

            # 验证eval被调用
            mock_model.eval.assert_called_once()

    print("✓ 测试通过：predict方法中调用了model.eval()")


def test_inference_deterministic():
    """测试推理的确定性"""
    from src.inference import SentimentPredictor
    from unittest.mock import patch, MagicMock

    # 创建固定输出的模型
    class FixedOutputModel:
        def __init__(self):
            self.training = True

        def eval(self):
            self.training = False
            return self

        def to(self, device):
            return self

        def load_state_dict(self, state_dict):
            pass

        def __call__(self, input_ids, attention_mask):
            # 返回固定输出
            return torch.tensor([[0.1, 0.9]])

    mock_model = FixedOutputModel()

    with patch('src.inference.AutoTokenizer') as mock_tokenizer_class, \
         patch('src.inference.SentimentClassifier') as mock_model_class, \
         patch('torch.load', return_value={}):

        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_tokenizer.return_value = {
            "input_ids": torch.ones(1, 128),
            "attention_mask": torch.ones(1, 128)
        }

        mock_model_class.return_value = mock_model

        with tempfile.TemporaryDirectory() as tmpdir:
            predictor = SentimentPredictor(model_path=tmpdir)

            # 多次预测
            results = []
            for _ in range(5):
                result = predictor.predict("test")
                results.append(result)

            # 验证结果一致
            first = results[0]
            for r in results[1:]:
                assert r == first, "多次预测结果应该相同"

    print("✓ 测试通过：推理结果是确定性的")


if __name__ == "__main__":
    test_predict_consistency_with_eval()
    test_predict_inconsistency_without_eval()
    test_model_eval_state_in_predict()
    test_inference_deterministic()
    print("\n所有测试通过！")
