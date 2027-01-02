"""Build the WLASL100 manifest (official split) from metadata files."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

META = Path(__file__).resolve().parent / "meta"
VIDEOS = Path(__file__).resolve().parent / "videos"


def main():
    nslt = json.load(open(META / "nslt_100.json"))
    class_list = {}
    for line in open(META / "wlasl_class_list.txt"):
        if not line.strip():
            continue
        idx, gloss = line.rstrip("\n").split("\t")
        class_list[int(idx)] = gloss

    full = json.load(open(META / "WLASL_v0.3.json"))
    # video_id -> official gloss in full metadata
    vid_to_gloss = {}
    for entry in full:
        for ins in entry["instances"]:
            vid_to_gloss.setdefault(str(ins["video_id"]), entry["gloss"])

    manifest = []
    for video_id, info in nslt.items():
        action = info["action"]
        label = int(action[0])
        frame_start, frame_end = (int(action[1]), int(action[2])) if len(action) >= 3 else (1, -1)
        mp4 = VIDEOS / f"{video_id}.mp4"
        manifest.append({
            "video_id": str(video_id),
            "label": label,
            "gloss": class_list.get(label, vid_to_gloss.get(str(video_id), "")),
            "split": info["subset"],
            "frame_start": frame_start,
            "frame_end": frame_end,
            "video_path": str(mp4) if mp4.exists() else None,
        })

    out = META / "wlasl100_manifest.json"
    out.write_text(json.dumps(manifest, indent=1))
    print(f"WLASL100 instances: {len(manifest)}")
    print("splits:", dict(Counter(m["split"] for m in manifest)))
    print("classes:", len(set(m["label"] for m in manifest)))
    present = sum(1 for m in manifest if m["video_path"])
    print(f"local videos available: {present}/{len(manifest)}")
    per_split_present = Counter(m["split"] for m in manifest if m["video_path"])
    print("local by split:", dict(per_split_present))


if __name__ == "__main__":
    main()
