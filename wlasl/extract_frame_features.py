"""Extract per-frame ImageNet-pretrained CNN features for WLASL100 clips.

Caches wlasl/features/<video_id>.npy of shape (T, D):
  T=16 frames sampled within the annotated clip range, D=512 (resnet18) or 2048 (resnet50).
These frozen features give the concept reasoners a real pretrained visual backbone
without fine-tuning it (feasible on Apple Silicon).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models as tvm
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
FEAT_DIR = ROOT / "features"

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sample_frames(cap, frame_start, frame_end, num_frames):
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, frame_start - 1) if frame_start > 0 else 0
    end = min(total, frame_end) if frame_end > 0 else total
    if end <= start:
        start, end = 0, total
    idxs = np.linspace(start, max(start, end - 1), num_frames).astype(int)
    frames = {}
    for f in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        if ok:
            frames[int(f)] = fr
    if len(frames) < max(1, num_frames // 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        want = set(idxs.tolist())
        frames = {}
        for f in range(start, end):
            ok, fr = cap.read()
            if not ok:
                break
            if f in want:
                frames[f] = fr
    return [frames[int(f)] for f in idxs if int(f) in frames]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50"])
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = getattr(tvm, args.backbone)(weights="DEFAULT")
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    for prm in model.parameters():
        prm.requires_grad = False

    manifest = json.load(open(META / "wlasl100_manifest.json"))
    FEAT_DIR.mkdir(exist_ok=True)
    available = [m for m in manifest if m["video_path"]]
    if args.limit:
        available = available[: args.limit]

    done = skip = fail = 0
    for m in available:
        vid = m["video_id"]
        out = FEAT_DIR / f"{vid}.npy"
        if out.exists():
            skip += 1
            continue
        try:
            cap = cv2.VideoCapture(m["video_path"])
            frames = sample_frames(cap, m["frame_start"], m["frame_end"], args.num_frames)
            cap.release()
            if not frames:
                raise RuntimeError("no frames")
            batch = []
            for fr in frames:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                t = TF.to_tensor(rgb)  # (3,H,W) in [0,1]
                t = TF.resize(t, [args.size, args.size], antialias=True)
                batch.append(t)
            x = torch.stack(batch)
            x = (x.to(device) - MEAN.to(device)) / STD.to(device)
            with torch.no_grad():
                feats = model(x).cpu().numpy().astype(np.float32)
            # pad/trim to fixed T
            if len(feats) < args.num_frames:
                feats = np.concatenate([feats, np.repeat(feats[-1:], args.num_frames - len(feats), 0)])
            np.save(out, feats[: args.num_frames])
            done += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            if fail <= 5:
                print(f"fail {vid}: {e}")
        if (done + skip) % 100 == 0:
            print(f"done={done} skip={skip} fail={fail}", flush=True)
    print(f"finished done={done} skip={skip} fail={fail} total={len(available)}")


if __name__ == "__main__":
    main()
