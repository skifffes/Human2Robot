#!/usr/bin/env python3
"""Side-by-side of a human keyframe and the translated robot keyframe (stage-2 evidence).

For every keyframe index in the episode's keyframes.json, shows the human frame that stage 2
conditioned on next to the PNG that the official FLUX model produced.

  python scripts/robotryon/viz_keyframes.py --episode <episode dir> --keyframes <stage-2 out dir> \
      --out <sheet.jpg>
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.episode, "keyframes.json")))
    idxs = meta["indices"]
    cap = cv2.VideoCapture(os.path.join(a.episode, "video_ego_view.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    pngs = sorted(glob.glob(os.path.join(a.keyframes, "keyframe_*.png")))
    if not pngs:
        raise SystemExit("no keyframe PNGs in %s" % a.keyframes)

    tiles = []
    for t, p in zip(idxs, pngs):
        hum = frames[min(t, len(frames) - 1)]
        rob = cv2.imread(p)
        # match heights, keep aspect
        h = 360
        hum = cv2.resize(hum, (int(hum.shape[1] * h / hum.shape[0]), h))
        rob = cv2.resize(rob, (int(rob.shape[1] * h / rob.shape[0]), h))
        pair = np.concatenate([hum, rob], axis=1)
        cv2.putText(pair, "human t=%d" % t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(pair, "RoboTryOn stage 2", (hum.shape[1] + 8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(pair)
    sheet = np.concatenate(tiles, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    cv2.imwrite(a.out, sheet)
    print("[keyframes] %s  (%d keyframes: %s)" % (a.out, len(pngs), idxs[:len(pngs)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
