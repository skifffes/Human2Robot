#!/usr/bin/env python3
"""Geometry-assisted input adapter: LIBERO-Ego annotations -> hand_data_{side}.npz

This is the **C group** of the Phase-2B plan.  It replaces the `hand` stage with
the dataset's own tracked hand geometry so that everything downstream (action,
smoothing, robot_inpaint) can be tested with *correct* 3-D hand input.

It is NOT a model and NOT an RGB-only result.  The provenance is recorded in
``geometry_assisted_meta.json`` next to the npz files, and the outputs live under
``outputs/ego2robot/geometry_assisted/`` only.

Coordinate conventions (all verified against the dataset README and the code):
  * ``frames/hand_pos``  world frame, metres, 25 WebXR joints per hand
  * ``frames/camera_c2w`` camera-to-world, OpenCV convention (x right, y down, z fwd)
  * camera frame: ``X_c = R_c2w.T @ (X_w - t_c2w)``
  * ``camera_K`` from the dataset; hand depth comes from the *annotations*, so no
    relative-scale (DA3) depth is involved anywhere in this path.

Joint order: the processor consumes OpenPose-21 (``kpts_3d`` = (T, 21, 3)); the
dataset ships WebXR-25.  The mapping below is explicit and lossy -- WebXR has an
extra joint per finger.  ``action_processor`` only reads wrist / thumb tip /
index tip / middle tip (indices 0, 4, 8, 12 for the right hand), so the mapping is
exact for every joint that matters and approximate elsewhere.

Usage
-----
    .venv/bin/python scripts/ego2robot/libe_geom_adapter.py \
        --episode-id libero_object/task02/demo_34 --slot 15
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import h5py
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS_ROOT = os.path.join(PROJECT_ROOT, "datasets", "LIBERO-Ego")
RAW = os.path.join(DS_ROOT, "raw")
SRC_ROOT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "rgb_only")
DST_ROOT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "geometry_assisted")

# WebXR-25 -> OpenPose-21 (right hand).  Values are WebXR indices.
# WebXR: 0 wrist | 1-4 thumb | 5-9 index | 10-14 middle | 15-19 ring | 20-24 pinky
# OpenPose: 0 wrist | 1-4 thumb | 5-8 index | 9-12 middle | 13-16 ring | 17-20 pinky
XR2OP_RIGHT = [
    0,            # 0  wrist
    1, 2, 3, 4,   # 1-4   thumb  (cmc, mcp, ip, tip)
    5, 6, 8, 9,   # 5-8   index  (mcp, pip, dip, tip)
    10, 11, 13, 14,  # 9-12 middle
    15, 16, 18, 19,  # 13-16 ring
    20, 21, 23, 24,  # 17-20 pinky
]


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array(
        [
            [1 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1 - (xx + yy)],
        ],
        dtype=np.float32,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-id", required=True)
    ap.add_argument("--slot", required=True)
    ap.add_argument("--side", default="right", choices=["left", "right"])
    args = ap.parse_args()

    slug = f"{args.slot}_{args.episode_id.replace('/', '_')}"
    src = os.path.join(SRC_ROOT, slug)
    dst = os.path.join(DST_ROOT, slug)
    if not os.path.isdir(src):
        raise SystemExit(f"prepared demo not found: {src}")

    # copy the already-good stages (depth / SAM3 / ProPainter) instead of re-running them
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for sub in ("hand_processor", "action_processor", "smoothing_processor", "asserts_diag"):
        p = os.path.join(dst, sub)
        if os.path.isdir(p):
            shutil.rmtree(p)
    for f in os.listdir(dst):
        if f.startswith("video_overlay_") or f.startswith("training_data_"):
            os.remove(os.path.join(dst, f))

    meta = json.load(open(os.path.join(dst, "meta.json")))
    frame_map = meta["frame_map_src_index"]          # out frame k -> source frame
    T_out = len(frame_map)

    ann = os.path.join(RAW, "demos", *args.episode_id.split("/")) + ".hdf5"
    with h5py.File(ann, "r") as f:
        K = f["camera_K"][()]
        c2w = f["frames/camera_c2w"][()]
        hp = f["frames/hand_pos"][()]                # (T,2,25,3) world metres
        hq = f["frames/hand_quat"][()]               # (T,2,25,4) wxyz
        hv = f["frames/hand_valid"][()]              # (T,2) bool

    side_idx = {"left": 0, "right": 1}[args.side]
    mapping = XR2OP_RIGHT  # same joint topology; left is mirrored by the caller

    kpts3d = np.zeros((T_out, 21, 3), dtype=np.float32)
    kpts2d = np.zeros((T_out, 21, 2), dtype=np.float32)
    eef_rot = np.zeros((T_out, 3, 3), dtype=np.float32)
    detected = np.zeros((T_out,), dtype=bool)

    for k, s in enumerate(frame_map):
        s = int(s)
        R = c2w[s, :3, :3]
        t = c2w[s, :3, 3]
        pts_w = hp[s, side_idx]                      # (25,3) world
        pts_c = (pts_w - t) @ R                      # world -> camera (R^T (x-t))
        pts21 = pts_c[mapping]                       # (21,3) camera frame, metres
        kpts3d[k] = pts21
        uv = (K @ pts21.T).T
        kpts2d[k] = uv[:, :2] / np.where(np.abs(uv[:, 2:3]) < 1e-9, 1e-9, uv[:, 2:3])
        if hv[s, side_idx]:
            detected[k] = True
            Rw = quat_wxyz_to_matrix(hq[s, side_idx, 0])   # wrist orientation, world
            eef_rot[k] = R.T @ Rw                          # -> camera frame

    # non-acting side: present but never detected (same as the RGB-only runs)
    other = "left" if args.side == "right" else "right"
    hpdir = os.path.join(dst, "hand_processor")
    os.makedirs(hpdir, exist_ok=True)

    np.savez_compressed(
        os.path.join(hpdir, f"hand_data_{args.side}.npz"),
        hand_detected=detected,
        kpts_2d=kpts2d,
        kpts_3d=kpts3d,
        frame_indices=np.arange(T_out),
        eef_rot=eef_rot,
    )
    np.savez_compressed(
        os.path.join(hpdir, f"hand_data_{other}.npz"),
        hand_detected=np.zeros((T_out,), dtype=bool),
        kpts_2d=np.zeros((T_out, 21, 2), dtype=np.float32),
        kpts_3d=np.zeros((T_out, 21, 3), dtype=np.float32),
        frame_indices=np.arange(T_out),
        eef_rot=np.zeros((T_out, 3, 3), dtype=np.float32),
    )

    z = kpts3d[detected][:, :, 2] if detected.any() else np.zeros((1,))
    prov = {
        "group": "geometry_assisted (C) — NOT an RGB-only result",
        "episode_id": args.episode_id,
        "demo_dir": os.path.relpath(dst, PROJECT_ROOT),
        "side": args.side,
        "uses_dataset_annotations": [
            "camera_K", "frames/camera_c2w", "frames/hand_pos",
            "frames/hand_quat", "frames/hand_valid",
        ],
        "frame_alignment": "out frame k -> source frame from meta.json frame_map_src_index (62.5 -> 25 fps)",
        "webxr25_to_openpose21": mapping,
        "mapping_note": "lossy: WebXR has 5 joints per finger, OpenPose 4. Exact for wrist/thumb tip/index tip/middle tip, approximate elsewhere.",
        "frames": int(T_out),
        "detected_frames": int(detected.sum()),
        "hand_z_camera_m": {"median": round(float(np.median(z)), 4),
                            "min": round(float(z.min()), 4),
                            "max": round(float(z.max()), 4)},
        "scale": "metric (dataset annotations); no DA3 relative depth is used on this path",
    }
    with open(os.path.join(dst, "geometry_assisted_meta.json"), "w") as f:
        json.dump(prov, f, indent=2)

    print(json.dumps({k: v for k, v in prov.items()
                      if k not in ("uses_dataset_annotations", "webxr25_to_openpose21")}, indent=2))
    print(f"\n-> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
