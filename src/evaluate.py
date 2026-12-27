"""Evaluate a saved checkpoint on the test set: metrics + plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from concepts.spec import CONCEPTS, IDX_TO_LETTER, IDX_TO_CONCEPTS, NUM_CONCEPTS
from data import DATA_DIR, MEAN, STD, load_csv
from predict import load_model

ROOT = Path(__file__).resolve().parent.parent
PLOT_DIR = ROOT / "results" / "plots"
METRIC_DIR = ROOT / "results" / "metrics"


def preprocess(images, model_args):
    # keep 1-channel input; BackboneClassifier handles upscaling/channel repeat internally
    x = torch.from_numpy(images)
    return (x - MEAN) / STD


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args()

    ckpt_path = Path(args.ckpt)
    name = ckpt_path.stem
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, train_args = load_model(ckpt_path, device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    history = ckpt.get("history", [])
    is_concept = train_args.model in ("cbm", "cem", "dcr")

    images, labels = load_csv(DATA_DIR / "sign_mnist_test.csv")
    x_all = preprocess(images, train_args)

    preds, probs_list, concept_probs = [], [], []
    with torch.no_grad():
        for i in range(0, len(x_all), args.batch_size):
            xb = x_all[i:i + args.batch_size].to(device)
            out = model(xb)
            if is_concept:
                logits, clogits = out
                concept_probs.append(torch.sigmoid(clogits).cpu().numpy())
            else:
                logits = out
            probs_list.append(torch.softmax(logits, 1).cpu().numpy())
            preds.append(logits.argmax(1).cpu().numpy())

    preds = np.concatenate(preds)
    probs = np.concatenate(probs_list)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(len(IDX_TO_LETTER))), zero_division=0)

    metrics = {
        "name": name, "model": train_args.model,
        "test_acc": float(acc), "test_macro_f1": float(macro_f1),
        "per_class": {
            IDX_TO_LETTER[i]: {"precision": float(precision[i]), "recall": float(recall[i]),
                               "f1": float(f1[i]), "support": int(support[i])}
            for i in range(len(IDX_TO_LETTER))
        },
        "classification_report": classification_report(
            labels, preds, target_names=[IDX_TO_LETTER[i] for i in range(len(IDX_TO_LETTER))],
            digits=4, zero_division=0),
    }

    if is_concept and concept_probs:
        cp = np.concatenate(concept_probs)
        c_true = IDX_TO_CONCEPTS[labels]
        c_pred = (cp > 0.5).astype(np.float32)
        per_concept = {CONCEPTS[c]: float((c_pred[:, c] == c_true[:, c]).mean())
                       for c in range(NUM_CONCEPTS)}
        metrics["concept_acc"] = float((c_pred == c_true).mean())
        metrics["per_concept_acc"] = per_concept

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    (METRIC_DIR / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    (METRIC_DIR / f"{name}_report.txt").write_text(metrics["classification_report"])

    # 1. training curves
    if history:
        ep = [h["epoch"] for h in history]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
        axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
        axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].grid(alpha=.3)
        axes[1].plot(ep, [h["train_acc"] for h in history], label="train")
        axes[1].plot(ep, [h["val_acc"] for h in history], label="val")
        axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend(); axes[1].grid(alpha=.3)
        fig.suptitle(f"{name} — training curves")
        fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_curves.png", dpi=140); plt.close(fig)

    # 2. confusion matrix (row-normalized)
    letters = [IDX_TO_LETTER[i] for i in range(len(IDX_TO_LETTER))]
    cm = confusion_matrix(labels, preds, labels=list(range(len(letters))))
    cm_norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(letters))); ax.set_xticklabels(letters)
    ax.set_yticks(range(len(letters))); ax.set_yticklabels(letters)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{name} — confusion matrix (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_confusion.png", dpi=140); plt.close(fig)

    # 3. per-class F1
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(letters, f1, color="#3b7dd8")
    ax.set_ylim(0, 1.05); ax.set_ylabel("F1"); ax.set_title(f"{name} — per-class F1")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_per_class.png", dpi=140); plt.close(fig)

    # 4. per-concept accuracy (concept models)
    if "per_concept_acc" in metrics:
        fig, ax = plt.subplots(figsize=(12, 4))
        vals = [metrics["per_concept_acc"][c] for c in CONCEPTS]
        ax.bar(CONCEPTS, vals, color="#2a9d8f")
        ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy")
        ax.set_title(f"{name} — per-concept accuracy (test)")
        ax.tick_params(axis="x", rotation=60)
        ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(PLOT_DIR / f"{name}_concepts.png", dpi=140); plt.close(fig)

    print(f"[{name}] TEST acc={acc:.4f} macro_f1={macro_f1:.4f}"
          + (f" concept_acc={metrics['concept_acc']:.4f}" if "concept_acc" in metrics else ""))
    print(f"plots -> {PLOT_DIR}/{name}_*.png")
    print(f"metrics -> {METRIC_DIR}/{name}_metrics.json")


if __name__ == "__main__":
    main()
