#!/usr/bin/env python3
"""Build the Mitty vs Ego2Robot comparison media (Phase 3).

Mitty's official inference writes one mp4 per sample that is a horizontal concat of
[input human | generated robot | ground-truth robot].  Since we feed the same clip as
"GT", panel 3 == panel 1, so the useful content is panel 2.

This script
  * splits that concat into panels and keeps the generated one,
  * builds a time-aligned comparison video 原视频 / Ego2Robot B / Mitty,
  * writes a keyframe contact sheet.

Time alignment: Ego2Robot's derived clip is 117 frames @25 fps (4.68 s) and Mitty's
output is 81 frames @24 fps (3.375 s).  We align by *normalised time* (t/T), resample
both to a common 96 frames, and record the mapping — no frame is silently duplicated
in the statistics.

Usage
-----
  python scripts/mitty/make_compare.py --mitty <batch_0.mp4> --ego-b <video_overlay...mp4>
        --human <video_L.mp4> --out-dir <dir> --name slot15
"""
from __future__ import annotations

import argparse
import json
import os

import av
import numpy as np


def read_frames(path):
    with av.open(path) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]


def write_video(path, frames, fps=24):
    h, w = frames[0].shape[:2]
    c = av.open(path, mode="w")
    st = c.add_stream("libx264", rate=fps)
    st.width, st.height, st.pix_fmt = w, h, "yuv420p"
    st.options = {"crf": "18"}
    for f in frames:
        for pkt in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            c.mux(pkt)
    for pkt in st.encode():
        c.mux(pkt)
    c.close()


def resize(frames, w, h):
    out = []
    for f in frames:
        img = av.VideoFrame.from_ndarray(f, format="rgb24").reformat(width=w, height=h)
        out.append(img.to_ndarray(format="rgb24"))
    return out


def norm_time_sample(frames, n_out):
    T = len(frames) - 1
    idx = np.linspace(0, T, n_out).round().astype(int)
    return [frames[i] for i in idx], idx.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mitty", required=True)
    ap.add_argument("--ego-b", required=True)
    ap.add_argument("--human", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-out", type=int, default=96)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    mf = read_frames(a.mitty)
    w3 = mf[0].shape[1] // 3
    gen = [f[:, 2 * w3:3 * w3] for f in mf]          # panel 2 = generated robot
    write_video(os.path.join(a.out_dir, f"mitty_robot_only_{a.name}.mp4"), gen, fps=24)

    ego = read_frames(a.ego_b)
    hum = read_frames(a.human)

    g96, gi = norm_time_sample(gen, a.n_out)
    e96, ei = norm_time_sample(ego, a.n_out)
    h96, hi = norm_time_sample(hum, a.n_out)

    H, W = 224, 416
    rows = [resize(h96, W, H), resize(e96, W, H), resize(g96, W, H)]
    grid = [np.concatenate([rows[r][i] for r in range(3)], axis=1) for i in range(a.n_out)]
    write_video(os.path.join(a.out_dir, f"compare_{a.name}.mp4"), grid, fps=24)

    # contact sheet: 4 key frames x 3 rows
    picks = [0, a.n_out // 3, 2 * a.n_out // 3, a.n_out - 1]
    tiles = []
    for i in picks:
        tiles.append(np.concatenate([rows[r][i] for r in range(3)], axis=0))
    sheet = np.concatenate(tiles, axis=1)
    import PIL.Image as Im
    Im.fromarray(sheet).save(os.path.join(a.out_dir, f"compare_sheet_{a.name}.jpg"), quality=92)

    info = {"name": a.name, "mitty_frames": len(gen), "ego_frames": len(ego),
            "human_frames": len(hum), "n_out": a.n_out,
            "mitty_idx": gi, "ego_idx": ei, "human_idx": hi,
            "panels": "row1=original human, row2=Ego2Robot B (RGB-only), row3=Mitty",
            "note": "aligned by normalised time; Mitty clip is 1.39x faster than the source"}
    with open(os.path.join(a.out_dir, f"compare_{a.name}.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[compare] {a.out_dir}/compare_{a.name}.mp4  ({a.n_out} frames, 3 rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
