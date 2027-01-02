"""Extract normalized hand + upper-body pose keypoint sequences from WLASL videos.

Output per video: wlasl/keypoints/<video_id>.npy, shape (T, 155) float32:
  - left hand 21*3 (x, y, z), right hand 21*3
  - upper-body pose: nose, shoulders, elbows, wrists, hips (10 * 3)
  - hand presence flags (2)
Coordinates are normalized to the shoulder center and shoulder width, so the
representation is translation/scale invariant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

META = Path(__file__).resolve().parent / "meta"
KP_DIR = Path(__file__).resolve().parent / "keypoints"

POSE_IDXS = [0, 11, 12, 13, 14, 15, 16, 23, 24]  # 9 points (nose, shoulders, elbows, wrists, hips)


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
        ok, frame = cap.read()
        if not ok:
            continue
        frames[int(f)] = frame
    # fallback: sequential read if seeking failed
    if len(frames) < max(1, num_frames // 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = {}
        for f in range(start, end):
            ok, frame = cap.read()
            if not ok:
                break
            if f in set(idxs.tolist()):
                frames[f] = frame
    return [frames[int(f)] for f in idxs if int(f) in frames]


def normalize(hand_l, hand_r, pose, flags):
    # shoulder center & width from pose landmarks (indices in the 9-point vector)
    sh_l = pose[1, :2]
    sh_r = pose[2, :2]
    if np.linalg.norm(sh_l) > 0 and np.linalg.norm(sh_r) > 0:
        center = (sh_l + sh_r) / 2.0
        scale = max(np.linalg.norm(sh_l - sh_r), 1e-3)
    else:
        pts = np.concatenate([hand_l[:, :2], hand_r[:, :2], pose[:, :2]])
        valid = pts[np.linalg.norm(pts, axis=1) > 0]
        center = valid.mean(0) if len(valid) else np.zeros(2)
        scale = 1.0
    out = []
    for arr in (hand_l, hand_r):
        a = arr.copy()
        a[:, :2] = (a[:, :2] - center) / scale
        out.append(a)
    p = pose.copy()
    p[:, :2] = (p[:, :2] - center) / scale
    return np.concatenate([out[0].reshape(-1), out[1].reshape(-1), p.reshape(-1), flags])


def extract_video(path: Path, frame_start: int, frame_end: int, num_frames: int, holistic) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = sample_frames(cap, frame_start, frame_end, num_frames)
    cap.release()
    seq = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = holistic.process(rgb)
        hand_l = np.zeros((21, 3), np.float32)
        hand_r = np.zeros((21, 3), np.float32)
        flags = np.zeros(2, np.float32)
        if res.left_hand_landmarks:
            hand_l = np.array([[lm.x, lm.y, lm.z] for lm in res.left_hand_landmarks.landmark], np.float32)
            flags[0] = 1.0
        if res.right_hand_landmarks:
            hand_r = np.array([[lm.x, lm.y, lm.z] for lm in res.right_hand_landmarks.landmark], np.float32)
            flags[1] = 1.0
        pose = np.zeros((9, 3), np.float32)
        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            pose = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in POSE_IDXS], np.float32)
        seq.append(normalize(hand_l, hand_r, pose, flags))
    if not seq:
        raise RuntimeError("no frames decoded")
    seq = np.stack(seq)
    # pad/trim to fixed T by repeating last frame or subsampling
    if len(seq) < num_frames:
        pad = np.repeat(seq[-1:], num_frames - len(seq), axis=0)
        seq = np.concatenate([seq, pad], 0)
    return seq[:num_frames].astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="0 = all available")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import mediapipe as mp

    manifest = json.load(open(META / "wlasl100_manifest.json"))
    KP_DIR.mkdir(exist_ok=True)
    available = [m for m in manifest if m["video_path"]]
    if args.limit:
        available = available[: args.limit]

    mp_holistic = mp.solutions.holistic
    status_path = KP_DIR / "extraction_status.json"
    status = json.load(open(status_path)) if status_path.exists() else {}
    ok = fail = skip = 0
    with mp_holistic.Holistic(static_image_mode=False, model_complexity=0,
                              min_detection_confidence=0.5) as holistic:
        for m in available:
            vid = m["video_id"]
            out_path = KP_DIR / f"{vid}.npy"
            if out_path.exists() and not args.overwrite:
                skip += 1
                continue
            try:
                seq = extract_video(Path(m["video_path"]), m["frame_start"], m["frame_end"],
                                    args.num_frames, holistic)
                np.save(out_path, seq)
                status[vid] = {"ok": True, "split": m["split"], "label": m["label"],
                               "hand_presence": float(seq[:, -2:].sum(1).mean())}
                ok += 1
            except Exception as e:  # noqa: BLE001
                status[vid] = {"ok": False, "error": str(e)}
                fail += 1
            if (ok + fail) % 100 == 0:
                print(f"processed ok={ok} fail={fail} skip={skip}", flush=True)
                status_path.write_text(json.dumps(status, indent=1))
    status_path.write_text(json.dumps(status, indent=1))
    print(f"done ok={ok} fail={fail} skip={skip} total_available={len(available)}")


if __name__ == "__main__":
    main()
