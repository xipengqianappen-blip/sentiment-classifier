# Sentiment Classifier

A lightweight sentiment analysis project using PyTorch and HuggingFace Transformers. Designed to fine-tune a small pre-trained model on a sentiment classification task, with full training, inference, and evaluation pipelines.

## Features

- Fine-tune `distilbert-base-uncased` for binary sentiment classification
- Training with configurable hyperparameters via YAML config
- Evaluation with Accuracy, Precision, Recall, F1-Score, and Confusion Matrix
- Single-text and batch inference
- Optimized for CPU and Apple Silicon (MPS)

## Project Structure

```
sentiment-classifier/
├── configs/
│   └── train_config.yaml       # Training hyperparameters
├── data/
│   └── (auto-downloaded)       # Dataset cache
├── src/
│   ├── __init__.py
│   ├── dataset.py              # Dataset loading & preprocessing
│   ├── model.py                # Model definition
│   ├── train.py                # Training loop
│   ├── evaluate.py             # Evaluation metrics
│   └── inference.py            # Inference pipeline
├── tests/
│   └── test_pipeline.py        # Unit tests
├── run_train.py                # Training entry point
├── run_inference.py            # Inference entry point
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python run_train.py --config configs/train_config.yaml
```

Training will:
- Download the IMDB dataset (subset for fast iteration)
- Fine-tune DistilBERT
- Save the best checkpoint to `outputs/`
- Print evaluation metrics after training

### 3. Run Inference

```bash
python run_inference.py --model_path outputs/best_model --text "This movie was absolutely wonderful!"
```

### 4. Run Tests

```bash
pytest tests/ -v
```

## Configuration

Edit `configs/train_config.yaml` to adjust:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | `distilbert-base-uncased` | HuggingFace model identifier |
| `max_length` | 128 | Max token sequence length |
| `batch_size` | 16 | Training batch size |
| `learning_rate` | 2e-5 | AdamW learning rate |
| `num_epochs` | 3 | Number of training epochs |
| `train_samples` | 2000 | Number of training samples |
| `val_samples` | 500 | Number of validation samples |

## Hardware

Tested on:
- Apple M1 (8GB) — uses MPS backend when available
- CPU fallback for any platform

## License

MIT
