#!/usr/bin/env python3
"""Summarise the WiLoR hand reconstruction written by the ``hand`` stage.

The official ``HandProcessor`` writes (per demo):

    hand_processor/hand_data_left.npz   , hand_data_right.npz
    hand_processor/hand_data_3d_left.npz, hand_data_3d_right.npz
    hand_processor/video_hand_overlay.mp4   (green = right, magenta = left)

This script only *reads* those files and reports the numbers the report needs
(prompt §7.5): detected-frame ratio, per-frame 3D joint availability, and the
left/right assignment.  It also copies the overlay video next to the other
visualisations so the HTML page can pick it up.

Usage
-----
    python scripts/ego2robot/viz_hand.py --demo-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np


def summarise(npz_path: str) -> dict:
    if not os.path.exists(npz_path):
        return {"exists": False}
    d = np.load(npz_path, allow_pickle=True)
    out = {"exists": True, "keys": {}}
    for k in d.files:
        v = d[k]
        shape = list(np.shape(v))
        out["keys"][k] = {"shape": shape, "dtype": str(np.asarray(v).dtype)}
    for k in ("hand_detected", "detected_frame_ids", "joints_cam", "joints",
              "eef_pos", "mano_transl"):
        if k in d.files:
            arr = np.asarray(d[k])
            out.setdefault("arrays", {})[k] = shape_marker(arr)
    if "hand_detected" in d.files:
        hd = np.asarray(d["hand_detected"]).astype(bool).reshape(-1)
        out["detected_frames"] = int(hd.sum())
        out["total_frames"] = int(hd.size)
        out["detected_ratio"] = round(float(hd.mean()), 4)
    elif "detected_frame_ids" in d.files:
        ids = np.asarray(d["detected_frame_ids"]).reshape(-1)
        out["detected_frames"] = int(ids.size)
        out["detected_frame_ids_head"] = ids[:10].tolist()
    return out


def shape_marker(arr: np.ndarray) -> dict:
    a = np.asarray(arr)
    m = {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "finite_ratio": round(float(np.isfinite(a).mean()), 4) if a.dtype.kind in "fc" else None,
    }
    if a.dtype.kind == "f" and a.size:
        m["abs_mean"] = round(float(np.nanmean(np.abs(a))), 5)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    args = ap.parse_args()
    demo = os.path.abspath(args.demo_dir)
    hp = os.path.join(demo, "hand_processor")
    viz = os.path.join(demo, "viz")
    os.makedirs(viz, exist_ok=True)

    stats = {"demo_dir": demo, "hand_processor_exists": os.path.isdir(hp)}
    for side in ("left", "right"):
        stats[side] = summarise(os.path.join(hp, f"hand_data_{side}.npz"))

    ov = os.path.join(hp, "video_hand_overlay.mp4")
    if os.path.exists(ov):
        dst = os.path.join(viz, "hand_overlay.mp4")
        shutil.copy2(ov, dst)
        stats["hand_overlay"] = "viz/hand_overlay.mp4"
        stats["hand_overlay_bytes"] = os.path.getsize(ov)

    # any file the processor produced, for the record
    if os.path.isdir(hp):
        stats["hand_processor_files"] = sorted(os.listdir(hp))

    with open(os.path.join(viz, "hand_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
