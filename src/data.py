"""Data loading, preprocessing, splits and augmentation for Sign Language MNIST."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from concepts.spec import IDX_TO_CONCEPTS, RAW_LABELS, RAW_TO_IDX

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

MEAN = 0.2860
STD = 0.3530


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    raw = df["label"].to_numpy()
    images = df.drop(columns=["label"]).to_numpy(dtype=np.float32) / 255.0
    images = images.reshape(-1, 1, 28, 28)
    labels = np.array([RAW_TO_IDX[int(r)] for r in raw], dtype=np.int64)
    return images, labels


def stratified_split(labels: np.ndarray, val_frac: float = 0.15, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return np.concatenate(train_idx), np.concatenate(val_idx)


class SignDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        return_concepts: bool = False,
        seed: int = 0,
    ):
        self.images = images
        self.labels = labels
        self.augment = augment
        self.return_concepts = return_concepts
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = torch.from_numpy(self.images[i])
        if self.augment:
            # small shifts and rotation via affine grid
            max_shift = 2.0 / 28.0
            tx = float(self.rng.uniform(-max_shift, max_shift))
            ty = float(self.rng.uniform(-max_shift, max_shift))
            angle = float(self.rng.uniform(-10.0, 10.0))
            scale = float(self.rng.uniform(0.95, 1.05))
            img = TF.affine(
                img, angle=angle, translate=[int(tx * 28), int(ty * 28)],
                scale=scale, shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.BILINEAR,
            )
        img = (img - MEAN) / STD
        y = int(self.labels[i])
        if self.return_concepts:
            return img, y, torch.from_numpy(IDX_TO_CONCEPTS[y].copy())
        return img, y


def get_loaders(
    backbone_input: str = "gray28",
    batch_size: int = 128,
    num_workers: int = 0,
    augment: bool = False,
    return_concepts: bool = False,
    seed: int = 42,
):
    """backbone_input: 'gray28' (1x28x28) or 'rgb224' (3x224x224)."""
    images, labels = load_csv(DATA_DIR / "sign_mnist_train.csv")
    test_images, test_labels = load_csv(DATA_DIR / "sign_mnist_test.csv")
    tr_idx, va_idx = stratified_split(labels, val_frac=0.15, seed=seed)

    from torch.utils.data import DataLoader

    def make(imgs, labs, aug, shuffle, s=seed):
        ds = SignDataset(imgs, labs, augment=aug, return_concepts=return_concepts, seed=s)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    train_loader = make(images[tr_idx], labels[tr_idx], augment, True, seed)
    val_loader = make(images[va_idx], labels[va_idx], False, False, seed + 1)
    test_loader = make(test_images, test_labels, False, False, seed + 2)
    return train_loader, val_loader, test_loader
