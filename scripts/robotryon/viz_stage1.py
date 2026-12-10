#!/usr/bin/env python3
"""Contact sheet of a preprocessed RoboTryOn episode (stage-1 evidence).

Draws, for a few frames: the human arm/hand mask (red tint), the manipulated-object mask
(green tint) and the 17 retargeted keypoints per hand, on top of the transcoded clip.

  python scripts/robotryon/viz_stage1.py --episode outputs/robotryon/rgb_only/slot15/episode \
      --out outputs/robotryon/rgb_only/slot15/stage1_sheet.jpg [--frames 4]
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (0, 8), (8, 9), (9, 10),
         (0, 11), (11, 12), (12, 13), (0, 14), (14, 15), (15, 16)]


def read_video(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=4)
    a = ap.parse_args()

    ep = a.episode
    video = read_video(os.path.join(ep, "video_ego_view.mp4"))
    mask = read_video(os.path.join(ep, "mask_ego_view.mp4"))
    obj = read_video(os.path.join(ep, "object_mask_ego_view.mp4"))
    kp = np.load(os.path.join(ep, "keypoints_ego_view.npz"))
    T = min(len(video), len(mask), kp["kp"].shape[0])
    picks = np.linspace(0, T - 1, a.frames).round().astype(int)

    tiles = []
    for t in picks:
        f = video[t].copy()
        m = cv2.cvtColor(mask[t], cv2.COLOR_BGR2GRAY) > 127
        f[m] = (0.35 * f[m] + 0.65 * np.array([40, 40, 220])).astype(np.uint8)
        if obj:
            o = cv2.cvtColor(obj[t], cv2.COLOR_BGR2GRAY) > 127
            f[o] = (0.35 * f[o] + 0.65 * np.array([60, 200, 60])).astype(np.uint8)
        for h, colour in ((0, (255, 180, 60)), (1, (60, 220, 255))):
            pts = kp["kp"][t, h]
            vis = kp["vis"][t, h]
            for i, j in EDGES:
                if vis[i] and vis[j]:
                    cv2.line(f, tuple(np.int32(pts[i])), tuple(np.int32(pts[j])), colour, 1)
            for k in range(pts.shape[0]):
                if vis[k]:
                    cv2.circle(f, tuple(np.int32(pts[k])), 2, colour, -1)
        cv2.putText(f, "t=%d" % t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(f)

    sheet = np.concatenate(tiles, axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    cv2.imwrite(a.out, sheet)
    print("[viz] %s  frames %s  (red=human arm mask, green=object, blue/yellow=keypoints)"
          % (a.out, picks.tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
