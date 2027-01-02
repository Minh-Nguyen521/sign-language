"""Train concept-based reasoners (CBM / CEM / DCR) on top of WLASL pose encoders.

Concept targets are clip-level phonological pseudo-labels derived from keypoints
(wlasl/concept_features.py). Encoder is a BiLSTM / TCN / SPOTER from train_pose.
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
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

from concept_features import CONCEPT_DIR, CONCEPTS, NUM_CONCEPTS
from train_pose import (CKPT_DIR, LOG_DIR, NUM_CLASSES, PLOT_DIR, RESULTS, WLASLDataset,
                        build_model, load_sequences)


class WLASLConceptDataset(WLASLDataset):
    def __init__(self, items, augment=False, seed=0):
        super().__init__(items, augment=augment, seed=seed)
        self.concepts = {it["video_id"]: np.load(CONCEPT_DIR / f"{it['video_id']}.npy")
                         for it in items}

    def __getitem__(self, i):
        seq, y = super().__getitem__(i)
        c = torch.from_numpy(self.concepts[self.items[i]["video_id"]].copy())
        return seq, y, c


class ConceptReasoner(nn.Module):
    def __init__(self, encoder_name="spoter", variant="cbm", feat_dim=None, embed_dim=64,
                 num_rules=64, dropout=0.2, collab=False):
        super().__init__()
        self.variant = variant
        self.collab = collab
        self.encoder = build_model(encoder_name)
        self.encoder.head = nn.Identity()
        # infer feature dim with a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(2, 16, 155)
            feat_dim = self.encoder.forward_features(dummy).shape[-1]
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
            # direct classification branch + learnable mixing weight alpha
            self.direct_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, NUM_CLASSES))
            self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        feats = self.encoder.forward_features(x)
        concept_logits = self.concept_head(feats)
        p = torch.sigmoid(concept_logits)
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
        return logits, concept_logits


def evaluate(model, loader, device, concept_weight=1.0):
    model.eval()
    ce = nn.CrossEntropyLoss()
    logits_all, labels_all, cpred_all, ctrue_all = [], [], [], []
    loss_sum = 0.0
    with torch.no_grad():
        for x, y, c in loader:
            x, y, c = x.to(device), y.to(device), c.to(device)
            logits, clogits = model(x)
            loss = ce(logits, y) + concept_weight * F.binary_cross_entropy_with_logits(clogits, c)
            loss_sum += loss.item() * y.size(0)
            logits_all.append(logits.cpu()); labels_all.append(y.cpu())
            cpred_all.append((torch.sigmoid(clogits) > 0.5).float().cpu()); ctrue_all.append(c.cpu())
    logits = torch.cat(logits_all); labels = torch.cat(labels_all).numpy()
    probs = torch.softmax(logits, 1)
    top5 = probs.topk(5, 1).indices.numpy()
    preds = top5[:, 0]
    classes = np.unique(labels)
    per_class = np.array([np.mean(preds[labels == c] == c) for c in classes])
    cp = torch.cat(cpred_all); ct = torch.cat(ctrue_all)
    return {
        "loss": loss_sum / len(labels),
        "top1": accuracy_score(labels, preds),
        "top5": float(np.mean([labels[i] in top5[i] for i in range(len(labels))])),
        "class_top1": float(per_class.mean()),
        "concept_acc": float((cp == ct).float().mean()),
        "per_concept": (cp == ct).float().mean(0).numpy(),
        "preds": preds, "labels": labels, "classes": classes, "per_class": per_class,
    }


def make_loader(items, augment, batch_size, shuffle, seed=0):
    return DataLoader(WLASLConceptDataset(items, augment=augment, seed=seed),
                      batch_size=batch_size, shuffle=shuffle)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="spoter", choices=["bilstm", "tcn", "spoter"])
    p.add_argument("--variant", default="cbm", choices=["cbm", "cem", "dcr"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--concept-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--collab", action="store_true",
                   help="dual-branch: direct head + alpha * concept reasoner logits")
    p.add_argument("--init-encoder", default=None,
                   help="path to a train_pose checkpoint to initialize the encoder")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    items = [i for i in load_sequences() if (CONCEPT_DIR / f"{i['video_id']}.npy").exists()]
    train_items = [i for i in items if i["split"] == "train"]
    val_items = [i for i in items if i["split"] == "val"]
    test_items = [i for i in items if i["split"] == "test"]
    name = args.name or f"{args.variant}_{args.encoder}_seed{args.seed}"
    print(f"[{name}] device={device} train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    for d in (RESULTS, CKPT_DIR, LOG_DIR, PLOT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log_f = open(LOG_DIR / f"{name}.log", "a")

    def log(msg):
        print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()

    train_loader = make_loader(train_items, not args.no_augment, args.batch_size, True, args.seed)
    val_loader = make_loader(val_items, False, args.batch_size, False)
    test_loader = make_loader(test_items, False, args.batch_size, False)

    model = ConceptReasoner(args.encoder, args.variant, collab=args.collab).to(device)
    if args.init_encoder:
        ckpt = torch.load(args.init_encoder, map_location="cpu", weights_only=False)
        src = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("head.")}
        missing, unexpected = model.encoder.load_state_dict(src, strict=False)
        log(f"initialized encoder from {args.init_encoder} (missing={len(missing)})")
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
    alpha_val = float(model.alpha.detach().cpu()) if args.collab else None
    log(f"[{name}] TEST top1={te['top1']:.4f} top5={te['top5']:.4f} "
        f"class_top1={te['class_top1']:.4f} concept_acc={te['concept_acc']:.4f} "
        f"time={elapsed:.1f}s best_epoch={best_epoch}"
        + (f" alpha={alpha_val:.4f}" if alpha_val is not None else ""))

    metrics = {"name": name, "variant": args.variant, "encoder": args.encoder,
               "params_m": round(n_params / 1e6, 3), "best_epoch": best_epoch,
               "collab": bool(args.collab), "alpha": alpha_val,
               "val_top1": float(best_val), "test_top1": float(te["top1"]),
               "test_top5": float(te["top5"]), "test_class_top1": float(te["class_top1"]),
               "test_concept_acc": float(te["concept_acc"]),
               "per_concept_acc": {n: float(v) for n, v in zip(CONCEPTS, te["per_concept"])},
               "train_n": len(train_items), "val_n": len(val_items), "test_n": len(test_items)}
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    # curves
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

    # per-concept accuracy
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(CONCEPTS, te["per_concept"], color="#2a9d8f")
    ax.set_xticks(range(len(CONCEPTS)))
    ax.set_xticklabels(CONCEPTS, rotation=55, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_title(f"{name} — per-concept accuracy (test)")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_concepts.png", dpi=140); plt.close(fig)

    # per-class top-1
    fig, ax = plt.subplots(figsize=(14, 4))
    names = [next(i["gloss"] for i in items if i["label"] == c) for c in te["classes"]]
    ax.bar(range(len(names)), te["per_class"], color="#3b7dd8")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_ylim(0, 1.05); ax.set_title(f"{name} — per-class top-1 on test")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_per_class.png", dpi=140); plt.close(fig)

    torch.save({"state_dict": best_state, "args": vars(args), "test_metrics": metrics,
                "history": history}, CKPT_DIR / f"{name}.pt")

    csv_path = RESULTS / "experiments_concepts.csv"
    row = {"name": name, "variant": args.variant + ("_collab" if args.collab else ""),
           "encoder": args.encoder,
           "params_m": round(n_params / 1e6, 3), "seed": args.seed,
           "augment": not args.no_augment, "best_epoch": best_epoch,
           "alpha": round(alpha_val, 4) if alpha_val is not None else "",
           "val_top1": round(best_val, 4), "test_top1": round(te["top1"], 4),
           "test_top5": round(te["top5"], 4), "test_class_top1": round(te["class_top1"], 4),
           "test_concept_acc": round(te["concept_acc"], 4),
           "train_n": len(train_items), "val_n": len(val_items), "test_n": len(test_items),
           "time_s": round(elapsed, 1)}
    rows = []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("name") != name] + [row]
    fields = list(row.keys())
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    log(f"saved -> {CKPT_DIR / f'{name}.pt'}")


if __name__ == "__main__":
    main()
