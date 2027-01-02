"""Unified training / evaluation script for all three directions."""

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
from sklearn.metrics import accuracy_score, f1_score

from data import get_loaders
from models.backbones import BackboneClassifier
from models.cnn import SmallCNN
from models.concepts import ConceptModel
from models.vit import CompactViT

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CKPT_DIR = RESULTS / "checkpoints"
LOG_DIR = RESULTS / "logs"


class Logger:
    """Print to stdout and append every line to results/logs/<name>.log."""

    def __init__(self, name: str):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"{name}.log"
        self.f = open(self.path, "a")

    def __call__(self, msg: str):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def build_model(args):
    if args.model == "cnn":
        return SmallCNN()
    if args.model == "vit_small":
        return CompactViT()
    if args.model in ("resnet50", "convnext_tiny", "vit_b_16"):
        return BackboneClassifier(
            args.model, pretrained=not args.no_pretrained,
            freeze_backbone=args.freeze, small_stem=args.small_stem,
        )
    if args.model in ("cbm", "cem", "dcr"):
        return ConceptModel(variant=args.model)
    raise ValueError(args.model)


def run_epoch(model, loader, device, criterion, optimizer=None, concept_weight=1.0):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_preds, all_labels = [], []
    all_cpreds, all_clabels = [], []

    for batch in loader:
        if len(batch) == 3:
            x, y, c = batch
            c = c.to(device)
        else:
            x, y = batch
            c = None
        x, y = x.to(device), y.to(device)

        with torch.set_grad_enabled(training):
            if isinstance(model, ConceptModel):
                logits, concept_logits = model(x)
                loss = criterion(logits, y)
                if c is not None:
                    loss = loss + concept_weight * nn.functional.binary_cross_entropy_with_logits(
                        concept_logits, c)
                cpred = (torch.sigmoid(concept_logits) > 0.5).float()
            else:
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * y.size(0)
        all_preds.append(logits.argmax(1).detach().cpu())
        all_labels.append(y.detach().cpu())
        if isinstance(model, ConceptModel) and c is not None:
            all_cpreds.append(cpred.detach().cpu())
            all_clabels.append(c.detach().cpu())

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    metrics = {
        "loss": total_loss / len(labels),
        "acc": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }
    if all_cpreds:
        cp = torch.cat(all_cpreds).numpy()
        cl = torch.cat(all_clabels).numpy()
        metrics["concept_acc"] = (cp == cl).mean()
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--small-stem", action="store_true")
    p.add_argument("--concept-weight", type=float, default=1.0)
    p.add_argument("--save", action="store_true")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    is_concept = args.model in ("cbm", "cem", "dcr")
    is_backbone = args.model in ("resnet50", "convnext_tiny", "vit_b_16")
    rgb224 = is_backbone and not args.small_stem

    train_loader, val_loader, test_loader = get_loaders(
        backbone_input="rgb224" if rgb224 else "gray28",
        batch_size=args.batch_size,
        augment=args.augment,
        return_concepts=is_concept,
        seed=args.seed,
    )

    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if args.model in ("cnn", "vit_small"):
        lr = args.lr or 1e-3
    elif is_backbone:
        lr = args.lr or (1e-3 if args.freeze else 1e-4)
    else:
        lr = args.lr or 1e-3

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    name = args.name or f"{args.model}_seed{args.seed}"
    log = Logger(name)
    log(f"[{name}] device={device} params={n_params/1e6:.2f}M trainable={n_trainable/1e6:.2f}M lr={lr} args={vars(args)}")

    best_val = -1.0
    best_state = None
    best_epoch = -1
    bad_epochs = 0
    t0 = time.time()
    history = []

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, device, criterion, optimizer, args.concept_weight)
        va = run_epoch(model, val_loader, device, criterion, None, args.concept_weight)
        scheduler.step()
        rec = {"epoch": epoch, "lr": scheduler.get_last_lr()[0],
               **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}}
        history.append(rec)
        msg = (f"epoch {epoch:02d} lr={rec['lr']:.2e} train_loss={tr['loss']:.4f} train_acc={tr['acc']:.4f} "
               f"val_loss={va['loss']:.4f} val_acc={va['acc']:.4f} val_f1={va['macro_f1']:.4f}")
        if "concept_acc" in va:
            msg += f" val_concept_acc={va['concept_acc']:.4f}"
        log(msg)
        if va["acc"] > best_val:
            best_val = va["acc"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                log(f"early stop at epoch {epoch} (best val_acc={best_val:.4f} @ {best_epoch})")
                break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    if args.model in ("resnet50", "convnext_tiny", "vit_b_16"):
        model.set_frozen(False)
    te = run_epoch(model, test_loader, device, criterion, None, args.concept_weight)
    log(f"[{name}] TEST acc={te['acc']:.4f} macro_f1={te['macro_f1']:.4f}"
        + (f" concept_acc={te['concept_acc']:.4f}" if "concept_acc" in te else "")
        + f" time={elapsed:.1f}s best_epoch={best_epoch}")

    RESULTS.mkdir(exist_ok=True)
    row = {
        "name": name, "model": args.model, "seed": args.seed,
        "params_m": round(n_params / 1e6, 3), "trainable_m": round(n_trainable / 1e6, 3),
        "augment": args.augment, "freeze": args.freeze, "small_stem": args.small_stem,
        "pretrained": not args.no_pretrained,
        "best_epoch": best_epoch,
        "val_acc": round(best_val, 4),
        "test_acc": round(te["acc"], 4),
        "test_macro_f1": round(te["macro_f1"], 4),
        "test_concept_acc": round(te["concept_acc"], 4) if "concept_acc" in te else "",
        "time_s": round(elapsed, 1),
    }
    log_path = RESULTS / "experiments.csv"
    file_exists = log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            w.writeheader()
        w.writerow(row)

    if args.save:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "args": vars(args),
                    "test_metrics": te, "history": history},
                   CKPT_DIR / f"{name}.pt")
        log(f"saved checkpoint -> {CKPT_DIR / f'{name}.pt'}")


if __name__ == "__main__":
    main()
