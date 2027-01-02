"""Extract frozen ResNet18 frame features for AUTSL RGB videos.

Input : videos/<signerX_sampleY>_color.mp4
Output: features/<signerX_sampleY>.npy, shape (T, 512) float32.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.9")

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


def load_clip(path: Path, num_frames: int, size: int) -> torch.Tensor | None:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        total = len(frames)
        cap.release()
        if not frames:
            return None
        idxs = np.linspace(0, total - 1, num_frames).astype(int)
        picked = [frames[int(i)] for i in idxs]
    else:
        idxs = np.linspace(0, max(0, total - 1), num_frames).astype(int)
        picked = []
        for f in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, fr = cap.read()
            if not ok:
                break
            picked.append(fr)
        if len(picked) < max(1, num_frames // 2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            want = set(idxs.tolist())
            picked = []
            for f in range(total):
                ok, fr = cap.read()
                if not ok:
                    break
                if f in want:
                    picked.append(fr)
        cap.release()
    if not picked:
        return None
    while len(picked) < num_frames:
        picked.append(picked[-1])
    batch = []
    for fr in picked[:num_frames]:
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        t = TF.to_tensor(rgb)
        t = TF.resize(t, [size, size], antialias=True)
        batch.append(t)
    return torch.stack(batch)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50"])
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--size", type=int, default=112)
    p.add_argument("--batch-clips", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = getattr(tvm, args.backbone)(weights="DEFAULT")
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    for prm in model.parameters():
        prm.requires_grad = False

    data = json.load(open(META / "manifest.json"))
    items = data["items"]
    items = [m for m in items if (ROOT / m["video_path"]).exists()]
    if args.limit:
        items = items[: args.limit]
    FEAT_DIR.mkdir(exist_ok=True)
    todo = [m for m in items if not (FEAT_DIR / f"{m['video_id']}.npy").exists()]
    print(f"device={device} available={len(items)} todo={len(todo)}", flush=True)

    pending = []
    done = fail = 0

    def flush() -> None:
        nonlocal done, fail, pending
        if not pending:
            return
        xs, ids = [], []
        for vid, x in pending:
            xs.append(x)
            ids.append(vid)
        batch = torch.cat(xs, 0).to(device)  # (B*T,3,H,W)
        batch = (batch - MEAN.to(device)) / STD.to(device)
        with torch.no_grad():
            feats = model(batch).cpu().numpy().astype(np.float32)
        feats = feats.reshape(len(ids), args.num_frames, -1)
        for vid, f in zip(ids, feats):
            np.save(FEAT_DIR / f"{vid}.npy", f)
            done += 1
        pending = []
        if (done + fail) % 200 < args.batch_clips:
            print(f"done={done} fail={fail} total={len(todo)}", flush=True)

    for m in todo:
        vid = m["video_id"]
        try:
            x = load_clip(ROOT / m["video_path"], args.num_frames, args.size)
            if x is None:
                raise RuntimeError("no frames")
            pending.append((vid, x))
            if len(pending) >= args.batch_clips:
                flush()
        except Exception as e:  # noqa: BLE001
            fail += 1
            if fail <= 10:
                print(f"fail {vid}: {e}", flush=True)
        if done and done % 1000 == 0 and not pending:
            print(f"progress done={done} fail={fail}", flush=True)
    flush()
    print(f"finished done={done} fail={fail} total={len(todo)}", flush=True)


if __name__ == "__main__":
    main()
