"""Download AUTSL shards from HuggingFace and keep only RGB color videos.

Sequential download -> extract only *_color.mp4 -> delete zip, to keep disk
usage low (depth videos are not stored).
"""

from __future__ import annotations

import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TMP = ROOT / "tmp"
VID = ROOT / "videos"
BASE = "https://huggingface.co/datasets/aipieces/AUTSL/resolve/main"
SPLITS = [("train", 57), ("val", 9), ("test", 8)]


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    VID.mkdir(parents=True, exist_ok=True)
    done = 0
    for split, n in SPLITS:
        for i in range(1, n + 1):
            shard = f"shard_{i:03d}_{n:03d}.zip"
            url = f"{BASE}/{split}/{shard}"
            zpath = TMP / shard
            t0 = time.time()
            print(f"[{split} {i}/{n}] downloading {shard}", flush=True)
            subprocess.run(
                ["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "5",
                 "--limit-rate", "8M", "-o", str(zpath), url],
                check=True,
            )
            print(f"[{split} {i}/{n}] extracting color videos", flush=True)
            with zipfile.ZipFile(zpath) as zf:
                members = [m for m in zf.namelist() if m.endswith("_color.mp4")]
                for m in members:
                    target = VID / Path(m).name
                    if target.exists():
                        continue
                    with zf.open(m) as src, open(target, "wb") as dst:
                        while True:
                            buf = src.read(1 << 20)
                            if not buf:
                                break
                            dst.write(buf)
            zpath.unlink()
            done += 1
            nvid = len(list(VID.glob("*.mp4")))
            print(f"[{split} {i}/{n}] ok members={len(members)} total_videos={nvid} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"done shards={done} videos={len(list(VID.glob('*.mp4')))}", flush=True)


if __name__ == "__main__":
    main()
