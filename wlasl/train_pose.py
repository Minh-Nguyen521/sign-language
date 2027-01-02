"""Train pose-based isolated sign language models on WLASL100 keypoints.

Models: bilstm, tcn, spoter (pose transformer).
Metrics: top-1 / top-5 instance-level and class-level (macro), per-class report.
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
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
KP_DIR = ROOT / "keypoints"
RESULTS = ROOT / "results"
CKPT_DIR = RESULTS / "checkpoints"
LOG_DIR = RESULTS / "logs"
PLOT_DIR = RESULTS / "plots"

INPUT_DIM = 155
NUM_CLASSES = 100


def load_sequences():
    manifest = json.load(open(META / "wlasl100_manifest.json"))
    items = []
    for m in manifest:
        kp = KP_DIR / f"{m['video_id']}.npy"
        if kp.exists():
            items.append({**m, "kp_path": str(kp)})
    return items


class WLASLDataset(Dataset):
    def __init__(self, items, augment=False, seed=0):
        self.items = items
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def _augment(self, seq):
        x = seq.copy()
        # temporal crop/resample: random stretch
        if self.rng.random() < 0.5:
            T = x.shape[0]
            start = self.rng.integers(0, 3)
            end = T - self.rng.integers(0, 3)
            if end - start >= 4:
                idx = np.linspace(start, end - 1, T).astype(int)
                x = x[idx]
        # small spatial rotation and scale on hand/pose xy coordinates
        if self.rng.random() < 0.7:
            angle = np.deg2rad(self.rng.uniform(-8, 8))
            scale = self.rng.uniform(0.95, 1.05)
            c, s = np.cos(angle) * scale, np.sin(angle) * scale
            for block in range(3):
                sl = slice(block * 63, block * 63 + 63) if block < 2 else slice(126, 153)
                pts = x[:, sl].reshape(-1, 21 if block < 2 else 9, 3)
                xy = pts[:, :, :2]
                x[:, sl] = np.stack([xy[..., 0] * c - xy[..., 1] * s,
                                     xy[..., 0] * s + xy[..., 1] * c,
                                     pts[:, :, 2]], -1).reshape(x.shape[0], -1)
        # keypoint noise + dropout
        if self.rng.random() < 0.5:
            x = x + self.rng.normal(0, 0.01, x.shape).astype(np.float32)
        if self.rng.random() < 0.5:
            x = x * (self.rng.random(x.shape) > 0.05)
        # temporal frame masking: zero some frames except flags
        if self.rng.random() < 0.3:
            for t in self.rng.choice(x.shape[0], size=min(3, x.shape[0]), replace=False):
                x[t, :-2] = 0
        return x.astype(np.float32)

    def __getitem__(self, i):
        it = self.items[i]
        seq = np.load(it["kp_path"]).astype(np.float32)
        if self.augment:
            seq = self._augment(seq)
        return torch.from_numpy(seq), int(it["label"])


class PoseBiLSTM(nn.Module):
    def __init__(self, dim=128, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(INPUT_DIM, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 4, NUM_CLASSES))

    def forward_features(self, x):
        h, _ = self.lstm(self.proj(x))
        w = torch.softmax(self.attn(h), dim=1)
        return torch.cat([(w * h).sum(1), h.mean(1)], dim=1)

    def forward(self, x):
        return self.head(self.forward_features(x))


class TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel=3, dilation=1, dropout=0.2):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation),
            nn.BatchNorm1d(c_out), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, dilation=dilation),
            nn.BatchNorm1d(c_out), nn.GELU(),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        y = self.net(x)
        y = y[..., : x.shape[-1]]
        return F.gelu(y + self.skip(x))


class PoseTCN(nn.Module):
    def __init__(self, dim=128, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(INPUT_DIM, dim), nn.LayerNorm(dim), nn.GELU())
        self.blocks = nn.Sequential(
            TCNBlock(dim, dim, dilation=1, dropout=dropout),
            TCNBlock(dim, dim, dilation=2, dropout=dropout),
            TCNBlock(dim, dim, dilation=4, dropout=dropout),
            TCNBlock(dim, dim, dilation=8, dropout=dropout),
        )
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, NUM_CLASSES))

    def forward_features(self, x):
        x = self.inp(x).transpose(1, 2)
        x = self.blocks(x)
        return x.mean(-1)

    def forward(self, x):
        return self.head(self.forward_features(x))


class Spotter(nn.Module):
    """Pose transformer: per-frame token embedding + temporal transformer encoder."""

    def __init__(self, dim=128, depth=4, heads=4, dropout=0.2, max_frames=64):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(INPUT_DIM, dim), nn.LayerNorm(dim), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_frames, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, NUM_CLASSES))

    def forward_features(self, x):
        h = self.embed(x) + self.pos[:, : x.shape[1]]
        cls = self.cls.expand(h.size(0), -1, -1)
        h = self.encoder(torch.cat([cls, h], 1))
        return self.norm(h[:, 0])

    def forward(self, x):
        return self.head(self.forward_features(x))


def build_model(name):
    if name == "bilstm":
        return PoseBiLSTM()
    if name == "tcn":
        return PoseTCN()
    if name == "spoter":
        return Spotter()
    raise ValueError(name)


def evaluate(model, loader, device, criterion):
    model.eval()
    losses, logits_all, labels_all = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(criterion(logits, y).item() * y.size(0))
            logits_all.append(logits.cpu())
            labels_all.append(y.cpu())
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all).numpy()
    probs = torch.softmax(logits, 1)
    top5 = probs.topk(5, dim=1).indices.numpy()
    preds = top5[:, 0]
    top1 = accuracy_score(labels, preds)
    top5_acc = np.mean([labels[i] in top5[i] for i in range(len(labels))])
    # class-level (macro) over classes present in labels
    classes, counts = np.unique(labels, return_counts=True)
    per_class = np.array([np.mean(preds[labels == c] == c) for c in classes])
    class_acc = float(per_class.mean())
    return {
        "loss": sum(losses) / len(labels),
        "top1": top1, "top5": top5_acc, "class_top1": class_acc,
        "preds": preds, "labels": labels, "probs": probs.numpy(),
        "classes": classes, "per_class": per_class, "counts": counts,
    }


def make_loader(items, augment, batch_size, shuffle, seed=0):
    return DataLoader(WLASLDataset(items, augment=augment, seed=seed), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="spoter")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    items = load_sequences()
    train_items = [i for i in items if i["split"] == "train"]
    val_items = [i for i in items if i["split"] == "val"]
    test_items = [i for i in items if i["split"] == "test"]
    name = args.name or f"{args.model}_seed{args.seed}"
    print(f"[{name}] device={device} train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    for d in (RESULTS, CKPT_DIR, LOG_DIR, PLOT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    log_f = open(log_path, "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    train_loader = make_loader(train_items, not args.no_augment, args.batch_size, True, args.seed)
    val_loader = make_loader(val_items, False, args.batch_size, False)
    test_loader = make_loader(test_items, False, args.batch_size, False)

    model = build_model(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_val = -1.0
    best_state, best_epoch, bad = None, -1, 0
    history = []
    t0 = time.time()
    log(f"[{name}] params={n_params/1e6:.2f}M args={vars(args)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * y.size(0)
        scheduler.step()
        train_loss = total / len(train_items)
        va = evaluate(model, val_loader, device, nn.CrossEntropyLoss())
        rec = {"epoch": epoch, "train_loss": train_loss, "val_loss": va["loss"],
               "val_top1": va["top1"], "val_top5": va["top5"], "val_class_top1": va["class_top1"]}
        history.append(rec)
        log(f"epoch {epoch:02d} train_loss={train_loss:.4f} val_loss={va['loss']:.4f} "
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
    te = evaluate(model, test_loader, device, nn.CrossEntropyLoss())
    log(f"[{name}] TEST top1={te['top1']:.4f} top5={te['top5']:.4f} "
        f"class_top1={te['class_top1']:.4f} time={elapsed:.1f}s best_epoch={best_epoch}")

    # metrics, report, plots
    metrics = {k: te[k] for k in ("top1", "top5", "class_top1", "loss")}
    metrics.update({"name": name, "model": args.model, "params_m": round(n_params / 1e6, 3),
                    "best_epoch": best_epoch, "val_top1": float(best_val),
                    "train_n": len(train_items), "val_n": len(val_items), "test_n": len(test_items),
                    "class_acc": {str(int(c)): float(a) for c, a in zip(te["classes"], te["per_class"])},
                    "class_count": {str(int(c)): int(n) for c, n in zip(te["classes"], te["counts"])}})
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    # training curves
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(ep, [h["val_top1"] for h in history], label="val top-1")
    axes[1].plot(ep, [h["val_class_top1"] for h in history], label="val class top-1")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.suptitle(f"{name} — training curves")
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_curves.png", dpi=140); plt.close(fig)

    # per-class top1 on test
    fig, ax = plt.subplots(figsize=(14, 4))
    order = te["classes"]
    names = [next(i["gloss"] for i in items if i["label"] == c) for c in order]
    ax.bar(range(len(order)), te["per_class"], color="#3b7dd8")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_ylim(0, 1.05); ax.set_title(f"{name} — per-class top-1 on test")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_per_class.png", dpi=140); plt.close(fig)

    # confusion matrix over test classes
    if len(order) > 0:
        cm = confusion_matrix(te["labels"], te["preds"], labels=list(order))
        fig, ax = plt.subplots(figsize=(11, 10))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(order))); ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(names, fontsize=6)
        ax.set_title(f"{name} — confusion matrix (test)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_confusion.png", dpi=140); plt.close(fig)

    torch.save({"state_dict": best_state, "args": vars(args), "test_metrics": metrics,
                "history": history}, CKPT_DIR / f"{name}.pt")

    csv_path = RESULTS / "experiments.csv"
    row = {"name": name, "model": args.model, "params_m": round(n_params / 1e6, 3),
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
    log(f"saved -> {CKPT_DIR / f'{name}.pt'}")


if __name__ == "__main__":
    main()
