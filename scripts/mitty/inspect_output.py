#!/usr/bin/env python3
"""Objective numbers for a generated Mitty clip (no ground truth available).

Reports only quantities that can be measured without a reference video, and marks
everything else as not-evaluated rather than guessing:
  frames, fps, duration, resolution
  flicker        : mean |I_t - I_{t-1}| in 0-255 units. This is an adjacent-frame
                   pixel difference, NOT a perceptual judgement of how bad the
                   flicker looks.
  motion_energy  : mean |I_t - I_0| (how much the clip changes overall)
  black_frames   : frames whose mean luminance < 8, i.e. a degenerate output
                   detector only. black_frames=0 does NOT mean the robot never
                   disappears or that the structure is stable.
  contact_zoom   : 2x upscaled crop of the lower-centre region at 4 timestamps
"""
from __future__ import annotations

import argparse
import json
import os

import av
import numpy as np
import PIL.Image as Im


def read(path):
    with av.open(path) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate) if st.average_rate else 0.0
        return [f.to_ndarray(format="rgb24") for f in c.decode(st)], fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    frames, fps = read(a.video)
    # Metrics must describe the GENERATED panel only.  The official output is a
    # vertical stack of [input human | generated robot | GT placeholder]; measuring
    # the whole file would mix in the untouched input rows.
    h, w = frames[0].shape[:2]
    if h == 672 and w == 416:
        frames = [f[224:448] for f in frames]
        panel = "generated (rows 224-448 of the official vertical stack)"
    elif h == 224 and w == 416:
        panel = "whole file (already a single panel)"
    else:
        raise SystemExit(
            "unknown layout %dx%d: refusing to measure. Expected the official 672x416 "
            "three-panel stack or a single 224x416 panel." % (h, w))
    n = len(frames)
    arr = np.stack([f.astype(np.float32) for f in frames])
    d1 = np.abs(np.diff(arr, axis=0)).mean() if n > 1 else 0.0
    d0 = np.abs(arr - arr[0]).mean() if n > 1 else 0.0
    lum = arr.mean(axis=(1, 2, 3))
    info = {
        "name": a.name, "panel_measured": panel, "frames": n, "fps": round(fps, 3),
        "duration_s": round(n / fps, 3) if fps else None,
        "resolution": list(frames[0].shape[:2]),
        "flicker": round(float(d1), 3),
        "motion_energy": round(float(d0), 3),
        "black_frames": int((lum < 8).sum()),
        "luma_min": round(float(lum.min()), 2), "luma_max": round(float(lum.max()), 2),
    }

    picks = np.linspace(0, n - 1, 4).round().astype(int)
    h, w = frames[0].shape[:2]
    y0, y1 = int(h * 0.45), h
    x0, x1 = int(w * 0.25), int(w * 0.75)
    tiles = []
    for i in picks:
        crop = Im.fromarray(frames[i][y0:y1, x0:x1])
        crop = crop.resize((crop.width * 2, crop.height * 2), Im.LANCZOS)
        tiles.append(np.array(crop))
    sheet = np.concatenate(tiles, axis=1)
    Im.fromarray(sheet).save(os.path.join(a.out_dir, f"contact_zoom_{a.name}.jpg"), quality=92)

    with open(os.path.join(a.out_dir, f"inspect_{a.name}.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
