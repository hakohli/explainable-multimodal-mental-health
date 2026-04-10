"""Data loading and preprocessing for wearable + behavioral datasets."""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


WEARABLE_FEATURES = ["heart_rate", "eda", "accelerometer_x", "accelerometer_y", "accelerometer_z", "skin_temp"]
BEHAVIORAL_FEATURES = ["app_usage_mins", "sleep_hours", "sleep_quality", "social_interactions", "screen_time", "steps"]
ALL_FEATURES = WEARABLE_FEATURES + BEHAVIORAL_FEATURES


class MentalHealthDataset(Dataset):
    """Multimodal dataset combining wearable and behavioral data."""

    def __init__(self, data_dir, split="train", seq_len=64, normalize=True):
        self.seq_len = seq_len
        self.wearable, self.behavioral, self.labels, self.user_ids = self._load(data_dir, split)
        if normalize:
            self.wearable = self._normalize(self.wearable)
            self.behavioral = self._normalize(self.behavioral)

    def _load(self, data_dir, split):
        """Load and align multimodal data. Override for specific datasets."""
        path = os.path.join(data_dir, f"{split}.npz")
        if os.path.exists(path):
            d = np.load(path, allow_pickle=True)
            return d["wearable"], d["behavioral"], d["labels"], d.get("user_ids", np.zeros(len(d["labels"])))

        # Generate synthetic data for testing
        print(f"No data found at {path}, generating synthetic data for testing...")
        n = {"train": 2000, "val": 400, "test": 400}.get(split, 500)
        wearable = np.random.randn(n, self.seq_len, len(WEARABLE_FEATURES)).astype(np.float32)
        behavioral = np.random.randn(n, self.seq_len, len(BEHAVIORAL_FEATURES)).astype(np.float32)
        labels = np.random.randint(0, 3, size=n)  # 3 classes: low/medium/high risk
        user_ids = np.random.randint(0, 50, size=n)
        return wearable, behavioral, labels, user_ids

    def _normalize(self, data):
        mean = data.mean(axis=(0, 1), keepdims=True)
        std = data.std(axis=(0, 1), keepdims=True) + 1e-8
        return (data - mean) / std

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "wearable": torch.tensor(self.wearable[idx], dtype=torch.float32),
            "behavioral": torch.tensor(self.behavioral[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "user_id": int(self.user_ids[idx]),
        }
