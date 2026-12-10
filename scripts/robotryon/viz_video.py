#!/usr/bin/env python3
"""Side-by-side of the human clip and the RoboTryOn-generated robot clip (stage-3 evidence).

  python scripts/robotryon/viz_video.py --human <episode dir> --robot <stage-3 video dir> \
      --out <compare.mp4>

Both sides are cropped to the same aspect (the model works at 16:9, 1024x576) and the robot side
is letterboxed into the human frame size, so the two can be watched frame by frame.
If the lengths differ the shorter one is frozen on its last frame (stage 3 may return a shorter
clip because of frames_range [49, 145]).
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np


def read_all(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out, fps


def find_video(d: str) -> str:
    for pat in ("*.mp4", "**/*.mp4"):
        hits = sorted(glob.glob(os.path.join(d, pat), recursive=True))
        if hits:
            return hits[0]
    raise SystemExit("no mp4 under %s" % d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True, help="episode dir (video_<view>.mp4)")
    ap.add_argument("--robot", required=True, help="stage-3 output dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="ego_view")
    a = ap.parse_args()

    hum, fps = read_all(os.path.join(a.human, "video_%s.mp4" % a.view))
    rob, _ = read_all(find_video(a.robot))
    n = max(len(hum), len(rob))
    H, W = hum[0].shape[:2]

    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * 2, H))
    for i in range(n):
        h = hum[min(i, len(hum) - 1)]
        r = rob[min(i, len(rob) - 1)]
        r = cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)
        pair = np.concatenate([h, r], axis=1)
        cv2.putText(pair, "human", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(pair, "RoboTryOn", (W + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(pair)
    writer.release()
    print("[compare] %s  human %d frames, robot %d frames, %.1f fps"
          % (a.out, len(hum), len(rob), fps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
