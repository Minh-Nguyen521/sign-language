"""Concept reasoners (CBM/CEM/DCR) on frozen ImageNet-pretrained CNN frame features.

Input: wlasl/features/<video_id>.npy (T, 512) from extract_frame_features.py.
Trainable temporal encoder + concept bottleneck + reasoner head.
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

from concept_features import CONCEPT_DIR, CONCEPTS, NUM_CONCEPTS
from train_concept import evaluate
from train_pose import (CKPT_DIR, LOG_DIR, NUM_CLASSES, PLOT_DIR, RESULTS, load_sequences)

FEAT_DIR = Path(__file__).resolve().parent / "features"


class FeatureSeqDataset(Dataset):
    def __init__(self, items, feat_dir, augment=False, seed=0):
        self.items = items
        self.feat_dir = Path(feat_dir)
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.concepts = {it["video_id"]: np.load(CONCEPT_DIR / f"{it['video_id']}.npy")
                         for it in items}

    def __len__(self):
        return len(self.items)

    def _augment(self, x):
        x = x.copy()
        if self.rng.random() < 0.5:
            T = x.shape[0]
            start, end = self.rng.integers(0, 3), T - self.rng.integers(0, 3)
            if end - start >= 4:
                x = x[np.linspace(start, end - 1, T).astype(int)]
        if self.rng.random() < 0.5:
            x = x + self.rng.normal(0, 0.02, x.shape).astype(np.float32)
        if self.rng.random() < 0.4:
            x = x * (self.rng.random(x.shape) > 0.05)
        if self.rng.random() < 0.3:
            for t in self.rng.choice(x.shape[0], size=min(3, x.shape[0]), replace=False):
                x[t] = 0
        return x.astype(np.float32)

    def __getitem__(self, i):
        it = self.items[i]
        x = np.load(self.feat_dir / f"{it['video_id']}.npy").astype(np.float32)
        if self.augment:
            x = self._augment(x)
        return torch.from_numpy(x), int(it["label"]), torch.from_numpy(self.concepts[it["video_id"]].copy())


class FrameFeatureEncoder(nn.Module):
    def __init__(self, in_dim=512, dim=128, depth=2, heads=4, dropout=0.2, max_frames=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, max_frames, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Identity()
        self.feature_dim = dim

    def forward_features(self, x):
        h = self.proj(x) + self.pos[:, : x.shape[1]]
        cls = self.cls.expand(h.size(0), -1, -1)
        h = self.encoder(torch.cat([cls, h], 1))
        return self.norm(h[:, 0])


class RGBConceptReasoner(nn.Module):
    def __init__(self, variant="cbm", in_dim=512, feat_dim=128, embed_dim=64,
                 num_rules=64, dropout=0.2, collab=False):
        super().__init__()
        self.variant = variant
        self.collab = collab
        self.encoder = FrameFeatureEncoder(in_dim=in_dim, dim=feat_dim, dropout=dropout)
        self.concept_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, NUM_CONCEPTS))
        if variant == "cbm":
            self.task_head = nn.Linear(NUM_CONCEPTS, NUM_CLASSES)
        elif variant == "cem":
            self.embed_dim = embed_dim
            self.pos_emb = nn.Parameter(torch.randn(NUM_CONCEPTS, embed_dim) * 0.1)
            self.neg_emb = nn.Parameter(torch.randn(NUM_CONCEPTS, embed_dim) * 0.1)
            self.task_head = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(NUM_CONCEPTS * embed_dim, 128),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(128, NUM_CLASSES))
        elif variant == "dcr":
            self.num_rules = num_rules
            self.rule_attn = nn.Parameter(torch.randn(num_rules, 2 * NUM_CONCEPTS) * 0.02)
            self.rule_to_class = nn.Linear(num_rules, NUM_CLASSES)
            self.temperature = 4.0
        else:
            raise ValueError(variant)
        if collab:
            self.direct_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, NUM_CLASSES))
            self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        feats = self.encoder.forward_features(x)
        clogits = self.concept_head(feats)
        p = torch.sigmoid(clogits)
        if self.variant == "cbm":
            logits = self.task_head(p)
        elif self.variant == "cem":
            emb = p.unsqueeze(-1) * self.pos_emb + (1 - p.unsqueeze(-1)) * self.neg_emb
            logits = self.task_head(emb.flatten(1))
        else:
            vals = torch.cat([p, 1 - p], dim=1)
            log_vals = torch.log(vals.clamp(1e-4, 1 - 1e-4))
            attn = torch.softmax(self.rule_attn * self.temperature, dim=1)
            rule_truth = torch.exp((log_vals.unsqueeze(1) * attn.unsqueeze(0)).sum(-1))
            logits = self.rule_to_class(rule_truth)
        if self.collab:
            logits = self.direct_head(feats) + self.alpha * logits
        return logits, clogits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="cbm", choices=["cbm", "cem", "dcr"])
    p.add_argument("--in-dim", type=int, default=512)
    p.add_argument("--features-dir", default=str(FEAT_DIR))
    p.add_argument("--collab", action="store_true")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--concept-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    feat_dir = Path(args.features_dir)
    items = [i for i in load_sequences()
             if (CONCEPT_DIR / f"{i['video_id']}.npy").exists()
             and (feat_dir / f"{i['video_id']}.npy").exists()]
    train_items = [i for i in items if i["split"] == "train"]
    val_items = [i for i in items if i["split"] == "val"]
    test_items = [i for i in items if i["split"] == "test"]
    name = args.name or f"rgb_{args.variant}_seed{args.seed}"
    print(f"[{name}] device={device} train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    for d in (RESULTS, CKPT_DIR, LOG_DIR, PLOT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_f = open(LOG_DIR / f"{name}.log", "a")

    def log(msg):
        print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()

    def make_loader(items, aug, shuffle, seed=0):
        return DataLoader(FeatureSeqDataset(items, feat_dir, augment=aug, seed=seed),
                          batch_size=args.batch_size, shuffle=shuffle)

    train_loader = make_loader(train_items, not args.no_augment, True, args.seed)
    val_loader = make_loader(val_items, False, False)
    test_loader = make_loader(test_items, False, False)

    model = RGBConceptReasoner(args.variant, in_dim=args.in_dim, collab=args.collab).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val, best_state, best_epoch, bad = -1.0, None, -1, 0
    history, t0 = [], time.time()
    log(f"[{name}] params={n_params/1e6:.2f}M args={vars(args)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y, c in train_loader:
            x, y, c = x.to(device), y.to(device), c.to(device)
            logits, clogits = model(x)
            loss = ce(logits, y) + args.concept_weight * F.binary_cross_entropy_with_logits(clogits, c)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * y.size(0)
        scheduler.step()
        va = evaluate(model, val_loader, device, args.concept_weight)
        rec = {"epoch": epoch, "train_loss": total / len(train_items), **
               {f"val_{k}": va[k] for k in ("loss", "top1", "top5", "class_top1", "concept_acc")}}
        history.append(rec)
        log(f"epoch {epoch:02d} train_loss={rec['train_loss']:.4f} val_loss={va['loss']:.4f} "
            f"val_top1={va['top1']:.4f} val_top5={va['top5']:.4f} "
            f"val_class_top1={va['class_top1']:.4f} val_concept_acc={va['concept_acc']:.4f}")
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
    te = evaluate(model, test_loader, device, args.concept_weight)
    log(f"[{name}] TEST top1={te['top1']:.4f} top5={te['top5']:.4f} "
        f"class_top1={te['class_top1']:.4f} concept_acc={te['concept_acc']:.4f} "
        f"time={elapsed:.1f}s best_epoch={best_epoch}")

    alpha_val = float(model.alpha.detach().cpu()) if args.collab else None
    enc_label = "resnet18_imagenet_finetuned" if "features_ft" in str(feat_dir) else "resnet18_imagenet_frozen"
    metrics = {"name": name, "variant": args.variant + ("_collab" if args.collab else ""),
               "encoder": enc_label, "alpha": alpha_val,
               "params_m": round(n_params / 1e6, 3), "best_epoch": best_epoch,
               "val_top1": float(best_val), "test_top1": float(te["top1"]),
               "test_top5": float(te["top5"]), "test_class_top1": float(te["class_top1"]),
               "test_concept_acc": float(te["concept_acc"]),
               "per_concept_acc": {n: float(v) for n, v in zip(CONCEPTS, te["per_concept"])},
               "train_n": len(train_items), "val_n": len(val_items), "test_n": len(test_items)}
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(ep, [h["val_top1"] for h in history], label="val top-1")
    axes[1].plot(ep, [h["val_class_top1"] for h in history], label="val class top-1")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=.3)
    axes[2].plot(ep, [h["val_concept_acc"] for h in history], label="val concept acc")
    axes[2].set_title("Concept accuracy"); axes[2].legend(); axes[2].grid(alpha=.3)
    fig.suptitle(f"{name} — training curves")
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_curves.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(CONCEPTS, te["per_concept"], color="#2a9d8f")
    ax.set_xticks(range(len(CONCEPTS)))
    ax.set_xticklabels(CONCEPTS, rotation=55, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_title(f"{name} — per-concept accuracy (test)")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_concepts.png", dpi=140); plt.close(fig)

    torch.save({"state_dict": best_state, "args": vars(args), "test_metrics": metrics,
                "history": history}, CKPT_DIR / f"{name}.pt")

    csv_path = RESULTS / "experiments_concepts.csv"
    row = {"name": name, "variant": args.variant + ("_collab" if args.collab else ""),
           "encoder": enc_label, "alpha": round(alpha_val, 4) if alpha_val is not None else "",
           "params_m": round(n_params / 1e6, 3), "seed": args.seed,
           "augment": not args.no_augment, "best_epoch": best_epoch,
           "val_top1": round(best_val, 4), "test_top1": round(te["top1"], 4),
           "test_top5": round(te["top5"], 4), "test_class_top1": round(te["class_top1"], 4),
           "test_concept_acc": round(te["concept_acc"], 4),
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
