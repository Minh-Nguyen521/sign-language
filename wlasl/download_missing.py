"""Download WLASL100 videos missing locally using yt-dlp (YouTube fallback)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

META = Path(__file__).resolve().parent / "meta"
VIDEOS = Path(__file__).resolve().parent / "videos"


def main():
    manifest = json.load(open(META / "wlasl100_manifest.json"))
    full = json.load(open(META / "WLASL_v0.3.json"))
    id_to_url = {}
    for entry in full:
        for ins in entry["instances"]:
            id_to_url.setdefault(str(ins["video_id"]), ins.get("url"))

    missing = [m for m in manifest if not (VIDEOS / f"{m['video_id']}.mp4").exists()]
    print(f"missing: {len(missing)}/{len(manifest)}")
    VIDEOS.mkdir(exist_ok=True)
    ok = 0
    for m in missing[:50]:
        vid = m["video_id"]
        url = id_to_url.get(vid)
        if not url:
            continue
        out = VIDEOS / f"{vid}.mp4"
        cmd = ["yt-dlp", "-q", "--no-playlist", "-f",
               "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480]/best",
               "--merge-output-format", "mp4", "-o", str(out), url]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0 and out.exists():
            ok += 1
        else:
            print(f"fail {vid}: {r.stderr.decode()[-120:]}")
    print(f"downloaded {ok} (ran on first 50 missing)")


if __name__ == "__main__":
    main()
