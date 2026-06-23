"""
PyTorch Dataset for router training.

Loads pre-computed features (N, D) and labels (N,) from disk.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, random_split


class RouterDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        assert len(features) == len(labels), "features/labels length mismatch"
        self.features = torch.from_numpy(features).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


def load_router_dataset(cfg: dict) -> tuple[RouterDataset, list[float]]:
    features_dir = Path(cfg["paths"]["features_dir"])
    labels_dir = Path(cfg["paths"]["labels_dir"])

    features = np.load(features_dir / "features.npy")
    labels = np.load(labels_dir / "labels.npy")
    sparsity_levels = np.load(labels_dir / "sparsity_levels.npy").tolist()

    print(f"Loaded features={features.shape}, labels={labels.shape}")
    return RouterDataset(features, labels), sparsity_levels


def split_dataset(
    dataset: RouterDataset,
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[RouterDataset, RouterDataset]:
    n_val = max(1, int(len(dataset) * val_split))
    n_train = len(dataset) - n_val
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [n_train, n_val], generator=generator)
