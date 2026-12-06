#!/usr/bin/env python3
"""Quantify + visualise the SAM3 arm mask produced by ``arm_segmentation``.

Reads ``segmentation_processor/masks_arm.npy`` written by the official
processor and produces, for the report (§7.5 item 6):

    viz/arm_mask_stats.json      per-frame coverage, empty-frame count
    viz/arm_mask_contact_sheet.jpg   5 frames, RGB | mask | overlay
    viz/arm_mask_overlay.mp4     RGB with the mask tinted red

Usage
-----
    python scripts/ego2robot/viz_arm_mask.py --demo-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os

import av
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    args = ap.parse_args()
    demo = os.path.abspath(args.demo_dir)
    viz = os.path.join(demo, "viz")
    os.makedirs(viz, exist_ok=True)

    m = np.load(os.path.join(demo, "segmentation_processor", "masks_arm.npy"))
    m = np.asarray(m).astype(bool)
    if m.ndim == 4:  # (T,1,H,W) -> (T,H,W)
        m = m[:, 0]
    T, H, W = m.shape

    video = os.path.join(demo, "video_L.mp4")
    with av.open(video) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]

    cover = m.reshape(T, -1).mean(axis=1)
    stats = {
        "num_frames": int(T),
        "frame_shape": [int(H), int(W)],
        "video_frames": len(frames),
        "frames_with_mask": int((cover > 0).sum()),
        "frames_empty": int((cover == 0).sum()),
        "mask_coverage_mean": round(float(cover.mean()), 5),
        "mask_coverage_max": round(float(cover.max()), 5),
        "mask_coverage_per_frame": [round(float(x), 5) for x in cover],
        "first_frame_with_mask": int(np.argmax(cover > 0)) if (cover > 0).any() else None,
    }

    # ---- overlay video ----
    n = min(len(frames), T)
    out = os.path.join(viz, "arm_mask_overlay.mp4")
    with av.open(out, "w") as oc:
        st = oc.add_stream("libx264", rate=25)
        st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.options = {"crf": "20", "preset": "medium"}
        for i in range(n):
            img = frames[i].copy()
            mk = m[i]
            img[mk] = (0.45 * img[mk] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
            f = av.VideoFrame.from_ndarray(img, format="rgb24")
            f.pts = i
            for pkt in st.encode(f):
                oc.mux(pkt)
        for pkt in st.encode(None):
            oc.mux(pkt)
    stats["overlay_video"] = "viz/arm_mask_overlay.mp4"

    # ---- contact sheet: RGB | mask | overlay, 5 columns ----
    try:
        import cv2
        picks = [int(round(i * (n - 1) / 4)) for i in range(5)]
        rows = []
        for i in picks:
            img = frames[i]
            mk = m[i]
            mask_rgb = np.stack([mk.astype(np.uint8) * 255] * 3, -1)
            ov = img.copy()
            ov[mk] = (0.45 * ov[mk] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
            rows.append(np.concatenate([img, mask_rgb, ov], axis=0))
        sheet = np.concatenate(rows, axis=1)
        p = os.path.join(viz, "arm_mask_contact_sheet.jpg")
        cv2.imwrite(p, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        stats["contact_sheet"] = "viz/arm_mask_contact_sheet.jpg"
        stats["contact_sheet_picks"] = picks
    except Exception as e:  # noqa: BLE001
        stats["contact_sheet_error"] = f"{type(e).__name__}: {e}"

    with open(os.path.join(viz, "arm_mask_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "mask_coverage_per_frame"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
