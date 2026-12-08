#!/usr/bin/env python3
"""Build the Mitty vs Ego2Robot comparison media (Phase 3).

Official Mitty inference writes one mp4 per sample: a **vertical** stack of three
416x224 panels -> 416 (W) x 672 (H):

    rows   0-223 : input human clip
    rows 224-447 : generated robot   <-- the only panel we care about
    rows 448-671 : "ground truth" slot (we feed the same clip, so it duplicates row 1)

An earlier revision of this script split along the width and took the third slice,
which produced garbage.  The layout is now asserted instead of assumed.

Time alignment: the LIBERO-Ego derived clip is 117 frames @25 fps (4.68 s) while each
Mitty panel is 81 frames @24 fps (3.375 s).  Everything is resampled by *normalised
time* to a common length so no method gets a frame-count advantage.

Spatial alignment: the source is 640x480 (4:3) but Mitty consumes 416x224 (~1.86:1),
i.e. the input adapter centre-crops ~28% of the height.  To keep the comparison
honest, the human and Ego2Robot rows are cropped **the same way** (centre-crop to the
matching aspect, then resize) instead of being stretched to 416x224.

Usage
-----
  python scripts/mitty/make_compare.py --mitty <batch_0.mp4> \
      --ego-b <canonical/video_overlay_Panda_shoulders.mp4> --human <video_L.mp4> \
      --out-dir <dir> --name slot15
"""
from __future__ import annotations

import argparse
import json
import os

import av
import numpy as np
import PIL.Image as Im

PANEL_H, PANEL_W = 224, 416
N_PANELS = 3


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
        for pkt in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
            c.mux(pkt)
    for pkt in st.encode():
        c.mux(pkt)
    c.close()


def split_panels(frames):
    """Return the generated panel; assert the official vertical three-panel layout."""
    h, w = frames[0].shape[:2]
    if h != PANEL_H * N_PANELS or w != PANEL_W:
        raise SystemExit(
            "unexpected Mitty output shape %dx%d; expected %dx%d (three panels stacked "
            "vertically)" % (h, w, PANEL_H * N_PANELS, PANEL_W)
        )
    return [f[PANEL_H:2 * PANEL_H] for f in frames]


def to_mitty_view(frames):
    """Centre-crop like the input adapter (keep aspect) then resize to the panel size."""
    h, w = frames[0].shape[:2]
    keep_h = min(int(round(w / (PANEL_W / PANEL_H))), h)
    y0 = (h - keep_h) // 2
    out = []
    for f in frames:
        crop = f[y0:y0 + keep_h]
        img = Im.fromarray(crop).resize((PANEL_W, PANEL_H), Im.LANCZOS)
        out.append(np.asarray(img))
    return out, {"source_hw": [h, w], "crop_y": [y0, y0 + keep_h], "out_hw": [PANEL_H, PANEL_W]}


def norm_time_sample(frames, n_out):
    idx = np.linspace(0, len(frames) - 1, n_out).round().astype(int)
    return [frames[i] for i in idx], idx.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mitty", required=True)
    ap.add_argument("--ego-b", required=True, help="Ego2Robot canonical overlay video")
    ap.add_argument("--human", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-out", type=int, default=96)
    ap.add_argument("--fps", type=float, default=24.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    raw_gen = split_panels(read_frames(a.mitty))
    write_video(os.path.join(a.out_dir, "mitty_robot_only_%s.mp4" % a.name), raw_gen, fps=24)

    ego_raw = read_frames(a.ego_b)
    hum_raw = read_frames(a.human)
    ego, ego_crop = to_mitty_view(ego_raw)
    hum, hum_crop = to_mitty_view(hum_raw)
    gen = raw_gen

    g, gi = norm_time_sample(gen, a.n_out)
    e, ei = norm_time_sample(ego, a.n_out)
    h, hi = norm_time_sample(hum, a.n_out)

    rows = [h, e, g]                      # 上: 原视频  中: Ego2Robot  下: Mitty
    grid = [np.concatenate([rows[r][i] for r in range(3)], axis=0) for i in range(a.n_out)]
    write_video(os.path.join(a.out_dir, "compare_%s.mp4" % a.name), grid, fps=a.fps)

    picks = [0, a.n_out // 3, 2 * a.n_out // 3, a.n_out - 1]
    tiles = [np.concatenate([rows[r][i] for r in range(3)], axis=0) for i in picks]
    Im.fromarray(np.concatenate(tiles, axis=1)).save(
        os.path.join(a.out_dir, "compare_sheet_%s.jpg" % a.name), quality=92)

    info = {
        "name": a.name,
        "layout": "rows: 0-223 input human, 224-447 generated robot, 448-671 GT placeholder",
        # real decoded frame counts of the three sources
        "mitty_frames": len(raw_gen),
        "ego_frames": len(ego_raw),
        "human_frames": len(hum_raw),
        "n_out": a.n_out, "fps": a.fps,
        "mitty_source_idx": gi, "ego_source_idx": ei, "human_source_idx": hi,
        "mitty_duration_s": round(len(raw_gen) / 24.0, 3),
        "ego_duration_s": round(len(ego_raw) / 25.0, 3),
        "human_duration_s": round(len(hum_raw) / 24.0, 3),
        "human_crop": hum_crop, "ego_crop": ego_crop,
        "stack": "vertical: human input view / Ego2Robot canonical / Mitty",
        "human_view": "the Mitty 81-frame input (same centre crop); the original "
                      "640x480 source has more frames and a different aspect",
        "honesty_note": "the top row is what Mitty actually consumed, not a re-encode "
                        "of the raw source; Ego2Robot is shown through the same crop",
        "time_note": "aligned by normalised time; Mitty clip is 1.39x faster than the source",
    }
    with open(os.path.join(a.out_dir, "compare_%s.json" % a.name), "w") as f:
        json.dump(info, f, indent=2)
    print("[compare] %s/compare_%s.mp4  (%d frames, 3 rows stacked)" % (a.out_dir, a.name, a.n_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
