"""Cache 16 sampled RGB frames per WLASL100 clip for end-to-end RGB fine-tuning.

Saves wlasl/frames/<video_id>.npy, shape (16, 112, 112, 3) uint8 RGB.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from extract_keypoints import sample_frames

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
OUT = ROOT / "frames"
SIZE = 112


def main():
    manifest = json.load(open(META / "wlasl100_manifest.json"))
    OUT.mkdir(exist_ok=True)
    items = [m for m in manifest if m["video_path"]]
    done = skip = fail = 0
    for m in items:
        vid = m["video_id"]
        out = OUT / f"{vid}.npy"
        if out.exists():
            skip += 1
            continue
        try:
            cap = cv2.VideoCapture(m["video_path"])
            frames = sample_frames(cap, m["frame_start"], m["frame_end"], 16)
            cap.release()
            if not frames:
                raise RuntimeError("no frames")
            arr = []
            for fr in frames:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                arr.append(rgb)
            arr = np.stack(arr).astype(np.uint8)
            if len(arr) < 16:
                arr = np.concatenate([arr, np.repeat(arr[-1:], 16 - len(arr), 0)])
            np.save(out, arr[:16])
            done += 1
        except Exception as e:  # noqa: BLE001
            print("fail", vid, e)
            fail += 1
        if (done + skip) % 200 == 0:
            print(f"done={done} skip={skip} fail={fail}", flush=True)
    print(f"finished done={done} skip={skip} fail={fail} total={len(items)}")


if __name__ == "__main__":
    main()
