"""Extract non-manual (face) features for WLASL100 clips using MediaPipe FaceMesh.

Saves wlasl/face/<video_id>.npy, shape (T, 10) float32:
  0 present        1.0 if a face was detected in the frame
  1 mouth_open     inner-lip vertical distance / face height
  2 mouth_wide     mouth corner distance / face width
  3 mouth_round    mouth_open / mouth_wide
  4 smile          mouth-corner height above lip center / face height
  5 brow_raise     brow-to-upper-eyelid vertical distance / face height
  6 brow_furrow    inner-brow distance / face width (small = furrowed)
  7 head_yaw       nose offset from eye midpoint / inter-eye distance
  8 head_pitch     nose height below eye midpoint / face height
  9 head_roll      eye-line angle (radians)

Frames are sampled identically to extract_keypoints.py (same frame_start/end, T=16).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from extract_keypoints import sample_frames

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
FACE_DIR = ROOT / "face"

# MediaPipe FaceMesh landmark indices
L_CHEEK, R_CHEEK = 234, 454
TOP_FOREHEAD, CHIN = 10, 152
L_EYE_OUT, R_EYE_OUT = 33, 263
L_EYE_UP, R_EYE_UP = 159, 386
L_BROW, R_BROW = 105, 334
L_BROW_IN, R_BROW_IN = 55, 285
LIP_UP_IN, LIP_LO_IN = 13, 14
LIP_L, LIP_R = 61, 291
NOSE = 1


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def face_features(landmarks, w, h):
    pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)
    fw = max(_dist(pts[L_CHEEK], pts[R_CHEEK]), 1e-3)
    fh = max(_dist(pts[TOP_FOREHEAD], pts[CHIN]), 1e-3)
    eye_l, eye_r = pts[L_EYE_OUT], pts[R_EYE_OUT]
    ied = max(_dist(eye_l, eye_r), 1e-3)
    eye_mid = (eye_l + eye_r) / 2.0

    mouth_open = _dist(pts[LIP_UP_IN], pts[LIP_LO_IN]) / fh
    mouth_wide = _dist(pts[LIP_L], pts[LIP_R]) / fw
    mouth_round = mouth_open / max(mouth_wide, 1e-3)
    lip_center_y = (pts[LIP_UP_IN][1] + pts[LIP_LO_IN][1]) / 2.0
    corner_y = (pts[LIP_L][1] + pts[LIP_R][1]) / 2.0
    smile = (lip_center_y - corner_y) / fh
    brow_y = (pts[L_BROW][1] + pts[R_BROW][1]) / 2.0
    eye_y = (pts[L_EYE_UP][1] + pts[R_EYE_UP][1]) / 2.0
    brow_raise = (eye_y - brow_y) / fh
    brow_furrow = _dist(pts[L_BROW_IN], pts[R_BROW_IN]) / fw
    head_yaw = (pts[NOSE][0] - eye_mid[0]) / ied
    head_pitch = (pts[NOSE][1] - eye_mid[1]) / fh
    head_roll = float(np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0]))
    return [1.0, mouth_open, mouth_wide, mouth_round, smile,
            brow_raise, brow_furrow, head_yaw, head_pitch, head_roll]


def extract_video(path, frame_start, frame_end, num_frames, face_mesh):
    cap = cv2.VideoCapture(str(path))
    frames = sample_frames(cap, frame_start, frame_end, num_frames)
    cap.release()
    rows = []
    for frame in frames:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            rows.append(face_features(lm, w, h))
        else:
            rows.append([0.0] * 10)
    if not rows:
        raise RuntimeError("no frames decoded")
    arr = np.array(rows, dtype=np.float32)
    if len(arr) < num_frames:
        pad = np.repeat(arr[-1:], num_frames - len(arr), axis=0)
        arr = np.concatenate([arr, pad], 0)
    return arr[:num_frames]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import mediapipe as mp

    manifest = json.load(open(META / "wlasl100_manifest.json"))
    FACE_DIR.mkdir(exist_ok=True)
    available = [m for m in manifest if m["video_path"]]
    if args.limit:
        available = available[: args.limit]

    status_path = FACE_DIR / "extraction_status.json"
    status = json.load(open(status_path)) if status_path.exists() else {}
    ok = fail = skip = 0
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=False,
                                         min_detection_confidence=0.5) as face_mesh:
        for m in available:
            vid = m["video_id"]
            out_path = FACE_DIR / f"{vid}.npy"
            if out_path.exists() and not args.overwrite:
                skip += 1
                continue
            try:
                arr = extract_video(Path(m["video_path"]), m["frame_start"],
                                    m["frame_end"], args.num_frames, face_mesh)
                np.save(out_path, arr)
                status[vid] = {"ok": True, "face_presence": float(arr[:, 0].mean())}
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
