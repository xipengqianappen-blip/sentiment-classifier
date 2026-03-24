"""
Dataset loading and preprocessing for sentiment classification.
"""

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer


class SentimentDataset(Dataset):
    """Wraps HuggingFace dataset into a PyTorch Dataset."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


def load_imdb_data(config):
    """
    Load IMDB dataset and return train/val splits.

    Args:
        config: dict with keys 'train_samples', 'val_samples',
                'model_name', 'max_length'

    Returns:
        train_dataset, val_dataset
    """
    dataset = load_dataset("imdb")

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    train_data = dataset["train"].shuffle(seed=42).select(
        range(config["train_samples"])
    )
    val_data = dataset["test"].shuffle(seed=42).select(
        range(config["val_samples"])
    )

    train_dataset = SentimentDataset(
        texts=train_data["text"],
        labels=train_data["label"],
        tokenizer=tokenizer,
        max_length=config["max_length"],
    )

    val_dataset = SentimentDataset(
        texts=val_data["text"],
        labels=val_data["label"],
        tokenizer=tokenizer,
        max_length=config["max_length"],
    )

    return train_dataset, val_dataset
