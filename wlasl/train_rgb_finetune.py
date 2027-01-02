"""End-to-end fine-tuning of an ImageNet ResNet18 on WLASL100 RGB frames.

Uses cached wlasl/frames/<video_id>.npy (16, 112, 112, 3) uint8.
No horizontal flip (sign handedness must be preserved).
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

from train_pose import (CKPT_DIR, LOG_DIR, NUM_CLASSES, PLOT_DIR, RESULTS, load_sequences)

ROOT = Path(__file__).resolve().parent
FRAME_DIR = ROOT / "frames"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ClipFrameDataset(Dataset):
    def __init__(self, items, num_frames=8, augment=False, seed=0):
        self.items = items
        self.num_frames = num_frames
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        arr = np.load(FRAME_DIR / f"{it['video_id']}.npy")  # (16,112,112,3) uint8
        T = arr.shape[0]
        idx = np.linspace(0, T - 1, self.num_frames)
        if self.augment:
            idx = idx + self.rng.integers(-1, 2, size=len(idx))
            idx = np.clip(idx, 0, T - 1)
        frame_idx = np.round(idx).astype(int)
        x = torch.from_numpy(arr[frame_idx].copy()).permute(0, 3, 1, 2).float() / 255.0
        if self.augment:
            # random crop / scale (spatial), brightness/contrast, frame dropout
            if self.rng.random() < 0.8:
                scale = float(self.rng.uniform(0.75, 1.0))
                size = int(round(112 * scale))
                top = int(self.rng.integers(0, 112 - size + 1))
                left = int(self.rng.integers(0, 112 - size + 1))
                x = x[:, :, top: top + size, left: left + size]
                x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
            x = x * float(self.rng.uniform(0.8, 1.2)) + float(self.rng.uniform(-0.08, 0.08))
            if self.rng.random() < 0.3:
                drop = self.rng.choice(len(x), size=min(2, len(x)), replace=False)
                x[drop] = 0.0
        x = (x - MEAN) / STD
        return x, int(it["label"])


class VideoResNet18(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # -> (N,512,1,1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512 * 2, num_classes),
        )

    def forward(self, x):
        # x: (B, T, 3, H, W)
        B, T = x.shape[:2]
        feats = self.features(x.reshape(B * T, *x.shape[2:])).flatten(1)
        feats = feats.reshape(B, T, -1)
        pooled = torch.cat([feats.mean(1), feats.max(1).values], dim=1)
        return self.head(pooled)


def topk_acc(logits, y, k):
    top = torch.topk(logits, k, dim=1).indices
    hit = (top == y.unsqueeze(1)).any(1).float()
    return hit.mean().item()


def evaluate(model, loader, device, k=(1, 5)):
    model.eval()
    correct = {kk: 0.0 for kk in k}
    n = 0
    losses = 0.0
    crit = nn.CrossEntropyLoss()
    all_pred = []
    all_y = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses += crit(logits, y).item() * y.size(0)
            for kk in k:
                correct[kk] += topk_acc(logits, y, kk) * y.size(0)
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_y.append(y.cpu().numpy())
            n += y.size(0)
    all_pred = np.concatenate(all_pred)
    all_y = np.concatenate(all_y)
    per_class = []
    for c in range(NUM_CLASSES):
        m = all_y == c
        if m.any():
            per_class.append(float(np.mean(all_pred[m] == c)))
    out = {f"top{kk}": correct[kk] / n for kk in k}
    out["loss"] = losses / n
    out["class_top1"] = float(np.mean(per_class)) if per_class else 0.0
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--name", default="rgb_resnet18_ft")
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    items = [i for i in load_sequences() if (FRAME_DIR / f"{i['video_id']}.npy").exists()]
    train_items = [i for i in items if i["split"] == "train"]
    val_items = [i for i in items if i["split"] == "val"]
    test_items = [i for i in items if i["split"] == "test"]

    for d in (RESULTS, CKPT_DIR, LOG_DIR, PLOT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_f = open(LOG_DIR / f"{args.name}.log", "a")

    def log(msg):
        print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()

    log(f"[{args.name}] device={device} train={len(train_items)} val={len(val_items)} "
        f"test={len(test_items)} args={vars(args)}")

    train_loader = DataLoader(ClipFrameDataset(train_items, args.num_frames, not args.no_augment, args.seed),
                              batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(ClipFrameDataset(val_items, args.num_frames, False),
                            batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(ClipFrameDataset(test_items, args.num_frames, False),
                             batch_size=args.batch_size, shuffle=False)

    model = VideoResNet18().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val, best_state, best_epoch, bad = -1.0, None, -1, 0
    history, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = crit(logits, y)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * y.size(0)
        scheduler.step()
        va = evaluate(model, val_loader, device)
        rec = {"epoch": epoch, "train_loss": total / len(train_items), **
               {f"val_{k}": va[k] for k in ("loss", "top1", "top5", "class_top1")}}
        history.append(rec)
        log(f"epoch {epoch:02d} train_loss={rec['train_loss']:.4f} val_loss={va['loss']:.4f} "
            f"val_top1={va['top1']:.4f} val_top5={va['top5']:.4f} val_class_top1={va['class_top1']:.4f}")
        if va["top1"] > best_val:
            best_val, best_epoch = va["top1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                log(f"early stop at epoch {epoch} (best val_top1={best_val:.4f} @ {best_epoch})")
                break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    te = evaluate(model, test_loader, device)
    log(f"[{args.name}] TEST top1={te['top1']:.4f} top5={te['top5']:.4f} "
        f"class_top1={te['class_top1']:.4f} time={elapsed:.1f}s best_epoch={best_epoch}")

    metrics = {"name": args.name, "model": "rgb_resnet18_ft", "params_m": round(n_params / 1e6, 3),
               "best_epoch": best_epoch, "val_top1": float(best_val),
               "test_top1": float(te["top1"]), "test_top5": float(te["top5"]),
               "test_class_top1": float(te["class_top1"]),
               "train_n": len(train_items), "val_n": len(val_items), "test_n": len(test_items)}
    (RESULTS / f"{args.name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [h["val_top1"] for h in history], label="val top-1")
    ax[1].plot(ep, [h["val_top5"] for h in history], label="val top-5")
    ax[1].set_title("Accuracy"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.suptitle(f"{args.name} — training curves")
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{args.name}_curves.png", dpi=140); plt.close(fig)

    torch.save({"state_dict": best_state, "args": vars(args), "test_metrics": metrics,
                "history": history}, CKPT_DIR / f"{args.name}.pt")

    csv_path = RESULTS / "experiments.csv"
    row = {"name": args.name, "model": "rgb_resnet18_ft", "params_m": round(n_params / 1e6, 3),
           "seed": args.seed, "augment": not args.no_augment, "best_epoch": best_epoch,
           "val_top1": round(best_val, 4), "test_top1": round(te["top1"], 4),
           "test_top5": round(te["top5"], 4), "test_class_top1": round(te["class_top1"], 4),
           "train_n": len(train_items), "val_n": len(val_items), "test_n": len(test_items),
           "time_s": round(elapsed, 1)}
    exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)
    log(f"saved -> {CKPT_DIR / f'{args.name}.pt'}")


if __name__ == "__main__":
    main()
