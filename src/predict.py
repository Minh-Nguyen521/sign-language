"""Run inference with a saved checkpoint on a CSV file or a single 28x28 image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from concepts.spec import CONCEPTS, IDX_TO_LETTER
from data import DATA_DIR, MEAN, STD, load_csv
from train import build_model


def load_model(ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = argparse.Namespace(**ckpt["args"])
    args.no_pretrained = True  # weights come from checkpoint; avoid re-download
    model = build_model(args)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--csv", default=str(DATA_DIR / "sign_mnist_test.csv"))
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, train_args = load_model(Path(args.ckpt), device)

    images, labels = load_csv(Path(args.csv))
    is_concept = train_args.model in ("cbm", "cem", "dcr")

    x = torch.from_numpy(images[: args.limit])
    x = (x - MEAN) / STD
    x = x.to(device)

    with torch.no_grad():
        out = model(x)
    if is_concept:
        logits, concept_logits = out
        probs = torch.sigmoid(concept_logits).cpu().numpy()
        for i in range(args.limit):
            active = [CONCEPTS[c] for c in np.where(probs[i] > 0.5)[0]]
            print(f"sample {i}: true={IDX_TO_LETTER[int(labels[i])]} "
                  f"pred={IDX_TO_LETTER[int(logits[i].argmax())]} concepts={active}")
    else:
        for i in range(args.limit):
            print(f"sample {i}: true={IDX_TO_LETTER[int(labels[i])]} "
                  f"pred={IDX_TO_LETTER[int(out[i].argmax())]}")


if __name__ == "__main__":
    main()
