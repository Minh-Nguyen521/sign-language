"""Baseline video model for AUTSL on frozen ResNet18 frame features.

Input: features/<video_id>.npy (T, 512). Temporal transformer -> 226 classes.
Official signer-independent train/val/test splits from manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.9")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
FEAT_DIR = ROOT / "features"
RESULTS = ROOT / "results"
CKPT_DIR = RESULTS / "checkpoints"
LOG_DIR = RESULTS / "logs"
NUM_CLASSES = 226


class FeatDataset(Dataset):
    def __init__(self, items, augment=False, seed=0):
        self.items = items
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def _augment(self, x):
        x = x.copy()
        T = x.shape[0]
        if self.rng.random() < 0.5:
            a, b = self.rng.integers(0, 2), T - self.rng.integers(0, 2)
            if b - a >= 4:
                x = x[np.linspace(a, b - 1, T).astype(int)]
        if self.rng.random() < 0.5:
            x = x + self.rng.normal(0, 0.02, x.shape).astype(np.float32)
        if self.rng.random() < 0.4:
            x = x * (self.rng.random(x.shape) > 0.05)
        if self.rng.random() < 0.3:
            for t in self.rng.choice(T, size=min(2, T), replace=False):
                x[t] = 0
        return x.astype(np.float32)

    def __getitem__(self, i):
        it = self.items[i]
        x = np.load(FEAT_DIR / f"{it['video_id']}.npy").astype(np.float32)
        if self.augment:
            x = self._augment(x)
        return torch.from_numpy(x), int(it["label"])


class TemporalEncoder(nn.Module):
    def __init__(self, in_dim=512, dim=128, depth=2, heads=4, dropout=0.2,
                 num_classes=NUM_CLASSES, max_frames=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_frames, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x):
        h = self.proj(x) + self.pos[:, : x.shape[1]]
        cls = self.cls.expand(h.size(0), -1, -1)
        h = self.encoder(torch.cat([cls, h], 1))
        return self.head(self.norm(h[:, 0]))


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    loss_sum = n = 0.0
    all_logits, all_y = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * y.size(0)
        n += y.size(0)
        all_logits.append(logits.cpu())
        all_y.append(y.cpu())
    logits = torch.cat(all_logits)
    y = torch.cat(all_y)
    top5 = logits.topk(5, dim=1).indices
    top1 = (top5[:, 0] == y).float().mean().item()
    top5_acc = (top5 == y.unsqueeze(1)).any(dim=1).float().mean().item()
    preds = top5[:, 0]
    class_acc = []
    for c in torch.unique(y):
        mask = y == c
        class_acc.append((preds[mask] == c).float().mean().item())
    return {
        "loss": loss_sum / max(n, 1),
        "top1": top1,
        "top5": top5_acc,
        "class_top1": float(np.mean(class_acc)) if class_acc else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--name", default="autsl_rgb_probe")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    data = json.load(open(META / "manifest.json"))
    items = [m for m in data["items"] if (FEAT_DIR / f"{m['video_id']}.npy").exists()]
    train = [m for m in items if m["split"] == "train"]
    val = [m for m in items if m["split"] == "val"]
    test = [m for m in items if m["split"] == "test"]
    name = args.name
    print(f"[{name}] device={device} train={len(train)} val={len(val)} test={len(test)}")

    for d in (RESULTS, CKPT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_f = open(LOG_DIR / f"{name}.log", "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    def make_loader(subset, augment, shuffle, seed=0):
        return DataLoader(FeatDataset(subset, augment, seed), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=0)

    train_loader = make_loader(train, not args.no_augment, True, args.seed)
    val_loader = make_loader(val, False, False)
    test_loader = make_loader(test, False, False)

    model = TemporalEncoder(dim=args.dim, depth=args.depth, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val, best_epoch, bad = -1.0, -1, 0
    t0 = time.time()
    log(f"[{name}] params={n_params/1e6:.2f}M args={vars(args)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = n = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = ce(logits, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * y.size(0)
            n += y.size(0)
        scheduler.step()
        va = evaluate(model, val_loader, device, ce)
        log(f"epoch {epoch:02d} train_loss={total/max(n,1):.4f} val_loss={va['loss']:.4f} "
            f"val_top1={va['top1']:.4f} val_top5={va['top5']:.4f} val_class_top1={va['class_top1']:.4f}")
        if va["top1"] > best_val:
            best_val, best_epoch, bad = va["top1"], epoch, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "classes": NUM_CLASSES},
                       CKPT_DIR / f"{name}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                log(f"early stop at epoch {epoch} (best val_top1={best_val:.4f} @ {best_epoch})")
                break

    ckpt = torch.load(CKPT_DIR / f"{name}.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    te = evaluate(model, test_loader, device, ce)
    elapsed = time.time() - t0
    log(f"[{name}] TEST top1={te['top1']:.4f} top5={te['top5']:.4f} "
        f"class_top1={te['class_top1']:.4f} loss={te['loss']:.4f} time={elapsed/60:.1f}min "
        f"best_epoch={best_epoch}")
    row = {
        "name": name,
        "dataset": "AUTSL",
        "modality": "RGB_frozen_resnet18_features",
        "split": "official_signer_independent",
        "num_classes": NUM_CLASSES,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "val_top1": f"{best_val:.4f}",
        "test_top1": f"{te['top1']:.4f}",
        "test_top5": f"{te['top5']:.4f}",
        "test_class_top1": f"{te['class_top1']:.4f}",
        "train_n": len(train),
        "val_n": len(val),
        "test_n": len(test),
        "minutes": f"{elapsed/60:.1f}",
        "params_m": f"{n_params/1e6:.3f}",
    }
    csv_path = RESULTS / "experiments.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
