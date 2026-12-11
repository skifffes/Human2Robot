#!/usr/bin/env python3
"""Contact sheets for the RoboTryOn result videos.

Two artefacts per episode:

  quality_<ep>.jpg   rows = sampled frames, columns = human | generated robot
  timeline_<ep>.jpg  generated video only, evenly sampled, for judging motion continuity

  python scripts/robotryon/viz_quality.py --episode slot15 --episodes-root outputs/robotryon/rgb_only \
      --out-dir outputs/robotryon/rgb_only/slot15
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np


def read(path: str):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def label(img, text, scale=0.7):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (len(text) * int(11 * scale) + 12, int(26 * scale + 10)), (0, 0, 0), -1)
    cv2.putText(out, text, (6, int(22 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--episodes-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--h", type=int, default=288)
    a = ap.parse_args()

    base = os.path.join(a.episodes_root, a.episode)
    hum = read(os.path.join(base, "episode", "video_ego_view.mp4"))
    rob = read(os.path.join(base, "video", "video_ego_view.mp4"))
    if not hum or not rob:
        raise SystemExit("%s: missing human or robot video" % a.episode)

    # align by relative position so the two columns show the same moment
    n = min(len(hum), len(rob))
    picks = [int(round(i * (n - 1) / (a.rows - 1))) for i in range(a.rows)]

    def fit(img):
        h, w = img.shape[:2]
        return cv2.resize(img, (int(w * a.h / h), a.h), interpolation=cv2.INTER_AREA)

    rows = []
    for t in picks:
        hf = label(fit(hum[t]), "human t=%d" % t)
        rf = label(fit(rob[t]), "robot t=%d" % t)
        rows.append(np.concatenate([hf, rf], axis=1))
    sheet = np.concatenate(rows, axis=0)
    os.makedirs(a.out_dir, exist_ok=True)
    q = os.path.join(a.out_dir, "quality_%s.jpg" % a.episode)
    cv2.imwrite(q, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    cols = 6
    tiles = []
    idx = np.linspace(0, len(rob) - 1, cols).round().astype(int)
    for t in idx:
        tiles.append(label(fit(rob[t]), "t=%d" % t))
    tl = os.path.join(a.out_dir, "timeline_%s.jpg" % a.episode)
    cv2.imwrite(tl, np.concatenate(tiles, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("[quality] %s -> %s , %s (human %d, robot %d frames)" % (a.episode, q, tl, len(hum), len(rob)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
