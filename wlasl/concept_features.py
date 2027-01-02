"""Derive clip-level phonological concept pseudo-labels from WLASL keypoint sequences.

Keypoint layout (see extract_keypoints.py), shape (T, 155):
  [0:63]   left hand 21x3
  [63:126] right hand 21x3
  [126:153] upper-body pose 9x3: nose, L/R shoulder, L/R elbow, L/R wrist, L/R hip
  [153:155] hand presence flags

Classic MediaPipe hand landmark indices:
  0 wrist; 4 thumb tip; 8 index tip; 12 middle tip; 16 ring tip; 20 pinky tip
  5/9/13/17 finger MCPs; 6/10/14/18 PIPs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
KP_DIR = ROOT / "keypoints"
CONCEPT_DIR = ROOT / "concepts"

CONCEPTS = [
    "thumb_ext", "index_ext", "middle_ext", "ring_ext", "pinky_ext",
    "thumb_index_touch", "fingers_spread", "open_palm", "fist",
    "two_hands", "hands_close",
    "loc_head", "loc_chest", "loc_low",
    "loc_x_neg", "loc_x_center", "loc_x_pos",
    "move_up", "move_down", "move_left", "move_right", "move_repeat",
]
NUM_CONCEPTS = len(CONCEPTS)

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]


def _hand_scale(hand):
    return max(np.linalg.norm(hand[9, :2] - hand[0, :2]), 1e-3)


def _frame_handshape(hand):
    """Per-frame: 5 finger extensions, pinch distance, mean fingertip spread (continuous)."""
    scale = _hand_scale(hand)
    wrist = hand[0, :2]
    ext = [1.0 if np.linalg.norm(hand[tip, :2] - wrist) >
           np.linalg.norm(hand[pip, :2] - wrist) * 1.05 else 0.0
           for tip, pip in zip(FINGER_TIPS, FINGER_PIPS)]
    touch = np.linalg.norm(hand[4, :2] - hand[8, :2]) / scale
    tips = hand[FINGER_TIPS, :2]
    pair = [np.linalg.norm(tips[i] - tips[j]) / scale
            for i in range(5) for j in range(i + 1, 5)]
    return np.array(ext, dtype=np.float32), float(touch), float(np.mean(pair))


def concepts_from_sequence(seq: np.ndarray) -> np.ndarray:
    T = seq.shape[0]
    left = seq[:, 0:63].reshape(T, 21, 3)
    right = seq[:, 63:126].reshape(T, 21, 3)
    flags = seq[:, 153:155]  # left, right presence

    # Dominant hand = the one with more present frames
    use_left = flags[:, 0].sum() >= flags[:, 1].sum()
    dom = left if use_left else right
    dom_flag = flags[:, 0] if use_left else flags[:, 1]
    valid = np.where(dom_flag > 0.5)[0]

    out = np.zeros(NUM_CONCEPTS, dtype=np.float32)
    if len(valid) == 0:
        return out

    # --- handshape from dominant hand (majority over present frames)
    exts, touches, spreads = [], [], []
    for t in valid:
        ex, touch, spread = _frame_handshape(dom[t])
        exts.append(ex); touches.append(touch); spreads.append(spread)
    exts = np.stack(exts)
    out[0:5] = (exts.mean(0) > 0.5).astype(np.float32)      # thumb..pinky extended
    out[5] = 1.0 if np.mean(np.array(touches) < 0.4) > 0.5 else 0.0
    out[6] = 1.0 if np.median(spreads) > 0.55 else 0.0
    four = exts[:, 1:]                                       # index..pinky
    out[7] = 1.0 if np.mean(four.mean(1) > 0.7) > 0.5 else 0.0   # open palm
    out[8] = 1.0 if np.mean(four.mean(1) < 0.25) > 0.5 else 0.0  # fist

    # --- two-hand concepts
    out[9] = 1.0 if (flags[:, 0].mean() > 0.3 and flags[:, 1].mean() > 0.3) else 0.0
    both = (flags[:, 0] > 0.5) & (flags[:, 1] > 0.5)
    if both.sum() > 0:
        lc = left[both].mean(1)[:, :2]
        rc = right[both].mean(1)[:, :2]
        out[10] = 1.0 if np.median(np.linalg.norm(lc - rc, axis=1)) < 0.45 else 0.0

    # --- location: mean hand centroid over all present hands
    cents = []
    for t in range(T):
        pts = []
        if flags[t, 0] > 0.5:
            pts.append(left[t].mean(0))
        if flags[t, 1] > 0.5:
            pts.append(right[t].mean(0))
        if pts:
            cents.append(np.mean(pts, axis=0))
    c = np.mean(cents, axis=0)
    y, x = float(c[1]), float(c[0])
    out[11] = 1.0 if y < -0.35 else 0.0        # head / above shoulders
    out[12] = 1.0 if -0.35 <= y <= 0.9 else 0.0  # chest
    out[13] = 1.0 if y > 0.9 else 0.0            # low / below chest
    out[14] = 1.0 if x < -0.25 else 0.0
    out[15] = 1.0 if -0.25 <= x <= 0.1 else 0.0
    out[16] = 1.0 if x > 0.1 else 0.0

    # --- movement: trajectory of dominant hand centroid
    if len(valid) >= 2:
        cc = dom[valid].mean(1)[:, :2]
        net = cc[-1] - cc[0]
        out[17] = 1.0 if net[1] < -0.1 else 0.0
        out[18] = 1.0 if net[1] > 0.1 else 0.0
        out[19] = 1.0 if net[0] < -0.1 else 0.0
        out[20] = 1.0 if net[0] > 0.1 else 0.0
        vel = np.diff(cc, axis=0)
        sx = np.sign(vel[:, 0][np.abs(vel[:, 0]) > 0.03])
        sy = np.sign(vel[:, 1][np.abs(vel[:, 1]) > 0.03])
        rev = int(np.sum(sx[1:] != sx[:-1])) + int(np.sum(sy[1:] != sy[:-1]))
        out[21] = 1.0 if rev >= 3 else 0.0

    assert len(out) == NUM_CONCEPTS
    return out


def main():
    manifest = json.load(open(META / "wlasl100_manifest.json"))
    CONCEPT_DIR.mkdir(exist_ok=True)
    n = 0
    for m in manifest:
        kp = KP_DIR / f"{m['video_id']}.npy"
        if not kp.exists():
            continue
        c = concepts_from_sequence(np.load(kp))
        np.save(CONCEPT_DIR / f"{m['video_id']}.npy", c)
        n += 1
    print(f"concepts for {n} clips -> {CONCEPT_DIR}")
    if n:
        arr = np.stack([np.load(CONCEPT_DIR / f"{m['video_id']}.npy")
                        for m in manifest if (CONCEPT_DIR / f"{m['video_id']}.npy").exists()])
        print("mean concept prevalence:")
        for name, v in zip(CONCEPTS, arr.mean(0)):
            print(f"  {name:20s} {v:.3f}")


if __name__ == "__main__":
    main()
