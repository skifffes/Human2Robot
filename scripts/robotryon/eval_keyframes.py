#!/usr/bin/env python3
"""Objective check of stage 2: how much of the scene survived the keyframe translation.

For every keyframe the official image model outputs a PNG (1024x576, its training aspect) and a
mask PNG that marks the region it was allowed to repaint (human arm + object hole). We resize the
output back to the video frame and report

  psnr_outside  PSNR over the pixels the model was NOT asked to edit  -> scene preservation
  psnr_inside   PSNR over the repainted region                       -> how much changed there
  edited_frac   fraction of pixels inside the mask

This is not a quality score for the generated robot (there is no reference for it); it only
separates "the scene was kept" from "the robot region was rewritten".

  python scripts/robotryon/eval_keyframes.py --episode <ep dir> --keyframes <stage-2 out dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--keyframes", required=True)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    idxs = json.load(open(os.path.join(a.episode, "keyframes.json")))["indices"]
    cap = cv2.VideoCapture(os.path.join(a.episode, "video_ego_view.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    H, W = frames[0].shape[:2]

    rows = []
    kfs = sorted(glob.glob(os.path.join(a.keyframes, "keyframe_*.png")))
    masks = sorted(glob.glob(os.path.join(a.keyframes, "mask_*.png")))
    for idx, kp, mp in zip(idxs, kfs, masks):
        # compare in the model's own geometry: bottom-anchored 16:9 crop, long edge 1024
        raw = frames[min(idx, len(frames) - 1)]
        oh, ow = cv2.imread(kp).shape[:2]
        ar_t = ow / oh
        h0, w0 = raw.shape[:2]
        if w0 / h0 > ar_t:
            nw, nh = int(round(h0 * ar_t)), h0
            x0, y0 = (w0 - nw) // 2, 0
        else:
            nw, nh = w0, int(round(w0 / ar_t))
            x0, y0 = 0, h0 - nh          # crop_anchor: bottom
        hum = cv2.resize(raw[y0:y0 + nh, x0:x0 + nw], (ow, oh), interpolation=cv2.INTER_AREA)
        out = cv2.imread(kp)
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
        if m.all():            # whole frame marked: nothing to compare outside
            continue
        # an empty mask (hand not in view) is legitimate: everything counts as "outside"
        rows.append({"frame": int(idx),
                     "psnr_outside": round(psnr(hum[~m], out[~m]), 2),
                     "psnr_inside": round(psnr(hum[m], out[m]), 2),
                     "edited_frac": round(float(m.mean()), 4)})

    if rows:
        agg = {"frames": len(rows),
               "psnr_outside_median": round(float(np.median([r["psnr_outside"] for r in rows])), 2),
               "psnr_inside_median": round(float(np.median([r["psnr_inside"] for r in rows])), 2),
               "edited_frac_median": round(float(np.median([r["edited_frac"] for r in rows])), 4),
               "per_frame": rows}
        print(json.dumps(agg, indent=2))
        if a.json_out:
            with open(a.json_out, "w") as f:
                json.dump(agg, f, indent=2)
    else:
        print("[]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
