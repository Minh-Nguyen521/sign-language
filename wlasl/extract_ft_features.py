"""Extract per-frame 512-d features from the fine-tuned ResNet18 checkpoint.

Reads wlasl/frames/<vid>.npy (16,112,112,3) uint8, writes
wlasl/features_ft/<vid>.npy shape (16, 512) float32.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.9")

import numpy as np
import torch

from train_rgb_finetune import FRAME_DIR, MEAN, STD, VideoResNet18

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "results/checkpoints/rgb_resnet18_ft.pt"))
    p.add_argument("--out-dir", default=str(ROOT / "features_ft"))
    p.add_argument("--batch-clips", type=int, default=2)
    args = p.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = VideoResNet18()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    backbone = model.features.to(device).eval()
    for prm in backbone.parameters():
        prm.requires_grad = False

    manifest = json.load(open(META / "wlasl100_manifest.json"))
    items = [m for m in manifest if (FRAME_DIR / f"{m['video_id']}.npy").exists()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    done = skip = 0
    batch_ids, batch_x = [], []

    def flush():
        nonlocal batch_ids, batch_x, done
        if not batch_ids:
            return
        x = torch.stack(batch_x)  # (B,16,3,H,W)
        B, T = x.shape[:2]
        x = x.reshape(B * T, *x.shape[2:]).to(device)
        with torch.no_grad():
            f = backbone(x).flatten(1)  # (B*T,512)
        f = f.reshape(B, T, -1).cpu().numpy().astype(np.float32)
        for vid, feat in zip(batch_ids, f):
            np.save(out_dir / f"{vid}.npy", feat)
        done += len(batch_ids)
        if done % 100 == 0:
            print(f"done={done}", flush=True)
        batch_ids, batch_x = [], []

    for m in items:
        vid = m["video_id"]
        if (out_dir / f"{vid}.npy").exists():
            skip += 1
            continue
        arr = np.load(FRAME_DIR / f"{vid}.npy")
        x = torch.from_numpy(arr.copy()).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        batch_ids.append(vid)
        batch_x.append(x)
        if len(batch_ids) >= args.batch_clips:
            flush()
    flush()
    print(f"finished done={done} skip={skip} total={len(items)}")


if __name__ == "__main__":
    main()
