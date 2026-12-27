"""ASL hand-shape concept specification for Sign Language MNIST.

Each concept is a binary attribute derived from the standard ASL alphabet
hand-shape description (J and Z are excluded from Sign MNIST because they
require motion). Concept labels are assigned per letter from that description;
this is the class-level pseudo-label used to supervise concept bottlenecks.
"""

from __future__ import annotations

import numpy as np

LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # 24 classes, no J/Z
RAW_LABELS = [i for i in range(26) if i not in (9, 25)]
RAW_TO_IDX = {raw: i for i, raw in enumerate(RAW_LABELS)}
IDX_TO_LETTER = {i: ch for i, ch in enumerate(LETTERS)}

CONCEPTS = [
    "thumb_ext",            # 0 thumb extended away from palm
    "index_ext",            # 1 index finger extended
    "middle_ext",           # 2 middle finger extended
    "ring_ext",             # 3 ring finger extended
    "pinky_ext",            # 4 pinky extended
    "thumb_across",         # 5 thumb tucked across the palm/fingers
    "fingers_spread",       # 6 extended fingers separated
    "thumb_index_touch",    # 7 thumb touches index (F/O)
    "thumb_middle_touch",   # 8 thumb touches middle (D/K/P)
    "thumb_under_two",      # 9 thumb under index+middle (N)
    "thumb_under_three",    # 10 thumb under index+middle+ring (M)
    "hooked_index",         # 11 index hooked/bent (X)
    "fingers_crossed",      # 12 index and middle crossed (R)
    "palm_down",            # 13 palm facing down, hand pointing down (P/Q)
    "thumb_under_index",    # 14 thumb tucked under index (T)
    "thumb_pinky_touch",    # 15 thumb holds pinky down (W)
]

_CONCEPT_VECTORS = {
    "A": {"thumb_ext": 1},
    "B": {"index_ext": 1, "middle_ext": 1, "ring_ext": 1, "pinky_ext": 1, "thumb_across": 1},
    "C": {"thumb_ext": 1, "index_ext": 1, "middle_ext": 1, "ring_ext": 1, "pinky_ext": 1},
    "D": {"index_ext": 1, "thumb_middle_touch": 1},
    "E": {"thumb_across": 1},
    "F": {"thumb_index_touch": 1, "middle_ext": 1, "ring_ext": 1, "pinky_ext": 1, "fingers_spread": 1},
    "G": {"thumb_ext": 1, "index_ext": 1},
    "H": {"index_ext": 1, "middle_ext": 1, "thumb_across": 1},
    "I": {"pinky_ext": 1, "thumb_across": 1},
    "K": {"thumb_ext": 1, "index_ext": 1, "middle_ext": 1, "thumb_middle_touch": 1},
    "L": {"thumb_ext": 1, "index_ext": 1, "fingers_spread": 1},
    "M": {"thumb_under_three": 1},
    "N": {"thumb_under_two": 1},
    "O": {"thumb_index_touch": 1, "index_ext": 1, "middle_ext": 1, "ring_ext": 1, "pinky_ext": 1},
    "P": {"index_ext": 1, "middle_ext": 1, "thumb_middle_touch": 1, "palm_down": 1},
    "Q": {"thumb_ext": 1, "index_ext": 1, "palm_down": 1},
    "R": {"index_ext": 1, "middle_ext": 1, "fingers_crossed": 1},
    "S": {"thumb_across": 1},
    "T": {"thumb_under_index": 1},
    "U": {"index_ext": 1, "middle_ext": 1},
    "V": {"index_ext": 1, "middle_ext": 1, "fingers_spread": 1},
    "W": {"index_ext": 1, "middle_ext": 1, "ring_ext": 1, "fingers_spread": 1, "thumb_pinky_touch": 1},
    "X": {"index_ext": 1, "hooked_index": 1, "thumb_across": 1},
    "Y": {"thumb_ext": 1, "pinky_ext": 1},
}

NUM_CONCEPTS = len(CONCEPTS)

LETTER_TO_CONCEPTS = {
    ch: np.array([_CONCEPT_VECTORS[ch].get(name, 0) for name in CONCEPTS], dtype=np.float32)
    for ch in LETTERS
}

IDX_TO_CONCEPTS = np.stack([LETTER_TO_CONCEPTS[ch] for ch in LETTERS])  # (24, 16)


def concepts_for_label(idx: int) -> np.ndarray:
    return IDX_TO_CONCEPTS[idx]


def concepts_for_raw_label(raw: int) -> np.ndarray:
    return concepts_for_label(RAW_TO_IDX[raw])
