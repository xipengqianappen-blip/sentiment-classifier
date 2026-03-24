"""
Training entry point for sentiment classifier.
"""

import argparse
import yaml
import torch
import random
import numpy as np

from src.dataset import load_imdb_data
from src.model import build_model
from src.train import train
from src.evaluate import evaluate_model, print_evaluation_report


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(description="Train Sentiment Classifier")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training config YAML",
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print("=" * 50)
    print("Sentiment Classifier - Training")
    print("=" * 50)
    print(f"Config: {args.config}")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print()

    # Set seed
    set_seed(config.get("seed", 42))

    # Load data
    print("Loading IMDB dataset...")
    train_dataset, val_dataset = load_imdb_data(config)
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples:   {len(val_dataset)}")

    # Build model
    print("\nBuilding model...")
    model, device = build_model(config)
    print(f"  Device: {device}")
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {param_count:,}")

    # Train
    print("\nStarting training...")
    model, history = train(model, train_dataset, val_dataset, config, device)

    # Final evaluation
    print("\nRunning final evaluation...")
    metrics = evaluate_model(model, val_dataset, device)
    print_evaluation_report(metrics)

    print("\nDone!")


if __name__ == "__main__":
    main()
