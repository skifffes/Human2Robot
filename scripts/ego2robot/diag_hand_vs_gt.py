#!/usr/bin/env python3
"""Geometry-assisted diagnostic: WiLoR hand output vs the LIBERO-Ego annotations.

IMPORTANT — this is **evaluation only**.  The HDF5 hand/camera data is *not* fed
to any model here: the RGB-only pipeline already finished writing its results,
and we only compare them afterwards against the ground truth that LIBERO-Ego
ships.  Output goes to a separate directory (``asserts_diag/``) and is labelled
"geometry-assisted", exactly as the research plan requires.

What is compared, per frame where WiLoR detected a hand:
  * 2D centroid distance  — WiLoR ``kpts_2d`` centroid vs the projection of the
    ground-truth 25 WebXR joints through ``camera_K`` and ``camera_c2w``.
  * bbox diagonal ratio   — size agreement (detects gross scale errors).
  * depth scale factor    — WiLoR camera-frame z vs ground-truth camera-frame z.

Usage
-----
    python scripts/ego2robot/diag_hand_vs_gt.py --demo-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os

import h5py
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(PROJECT_ROOT, "datasets", "LIBERO-Ego", "raw")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--episode-id", default="libero_object/task02/demo_34")
    ap.add_argument("--side", default="right", choices=["left", "right"])
    args = ap.parse_args()

    demo = os.path.abspath(args.demo_dir)
    hp = os.path.join(demo, "hand_processor")
    out_dir = os.path.join(demo, "asserts_diag")
    os.makedirs(out_dir, exist_ok=True)

    z = np.load(os.path.join(hp, f"hand_data_{args.side}.npz"), allow_pickle=True)
    hd = np.asarray(z["hand_detected"]).reshape(-1).astype(bool)
    k2 = np.asarray(z["kpts_2d"])
    k3 = np.asarray(z["kpts_3d"])

    ann = os.path.join(RAW, "demos", *args.episode_id.split("/")) + ".hdf5"
    with h5py.File(ann, "r") as f:
        K = f["camera_K"][()]
        c2w = f["frames/camera_c2w"][()]
        hp_gt = f["frames/hand_pos"][()]
        hv_gt = f["frames/hand_valid"][()]
        W, H = f.attrs["image_size"]

    # ---- P0-1 FIX: the model runs at 25 fps, the annotations at 62.5 fps.
    # Frame i of the model is source frame frame_map[i]; comparing i with i was wrong.
    meta = json.load(open(os.path.join(demo, "meta.json")))
    fmap = np.asarray(meta["frame_map_src_index"], dtype=np.int64)
    c2w = c2w[fmap]
    hp_gt = hp_gt[fmap]
    hv_gt = hv_gt[fmap]
    assert len(fmap) >= len(hd), f"frame map shorter than model output ({len(fmap)} < {len(hd)})"

    side_idx = 0 if args.side == "left" else 1
    R_c2w = c2w[:, :3, :3]
    t_c2w = c2w[:, :3, 3]
    # world -> camera (OpenCV): X_c = R_c2w^T (X_w - t_c2w)
    pts_w = hp_gt[:, side_idx]                      # (T,25,3)
    pts_c = np.einsum("tji,tkj->tki", R_c2w, pts_w - t_c2w[:, None, :])
    zc = pts_c[..., 2]
    uv = np.einsum("ij,tkj->tki", K, pts_c)
    uv = uv[..., :2] / np.where(np.abs(zc[..., None]) < 1e-9, 1e-9, zc[..., None])

    n = min(len(hd), uv.shape[0])
    rows = []
    for i in range(n):
        if not hd[i]:
            continue
        g = uv[i]
        # keep only finite joints that are in front of the camera (z > 0)
        m = np.isfinite(g).all(axis=1) & (zc[i] > 1e-3)
        if m.sum() < 3:
            continue
        gc = g[m].mean(axis=0)
        pc = np.asarray(k2[i]).reshape(-1, 2).mean(axis=0)
        g_diag = float(np.linalg.norm(g[m].max(0) - g[m].min(0)))
        p_diag = float(np.linalg.norm(np.asarray(k2[i]).reshape(-1, 2).max(0)
                                     - np.asarray(k2[i]).reshape(-1, 2).min(0)))
        rows.append({
            "frame": int(i),
            "centroid_dist_px": round(float(np.linalg.norm(gc - pc)), 2),
            "bbox_diag_ratio": round(p_diag / max(g_diag, 1e-6), 3),
            "wi_lor_z": round(float(np.asarray(k3[i]).reshape(-1, 3)[:, 2].mean()), 3),
            "gt_z": round(float(np.nanmean(zc[i][hv_gt[i, side_idx]])), 3),
        })

    cd = np.array([r["centroid_dist_px"] for r in rows]) if rows else np.array([])
    br = np.array([r["bbox_diag_ratio"] for r in rows]) if rows else np.array([])
    zr = np.array([r["wi_lor_z"] / max(r["gt_z"], 1e-6) for r in rows]) if rows else np.array([])

    summary = {
        "mode": "geometry-assisted DIAGNOSTIC (evaluation only, not used for inference)",
        "episode_id": args.episode_id,
        "side": args.side,
        "frames_total": int(n),
        "frames_detected": int(hd[:n].sum()),
        "detection_ratio": round(float(hd[:n].mean()), 4),
        "comparable_frames": len(rows),
        "centroid_dist_px": {
            "mean": round(float(cd.mean()), 2) if len(cd) else None,
            "median": round(float(np.median(cd)), 2) if len(cd) else None,
            "p90": round(float(np.percentile(cd, 90)), 2) if len(cd) else None,
        },
        "bbox_diag_ratio": {
            "median": round(float(np.median(br)), 3) if len(br) else None,
            "p10": round(float(np.percentile(br, 10)), 3) if len(br) else None,
            "p90": round(float(np.percentile(br, 90)), 3) if len(br) else None,
        },
        "depth_scale_factor_wilor_over_gt": {
            "median": round(float(np.median(zr)), 2) if len(zr) else None,
            "min": round(float(zr.min()), 2) if len(zr) else None,
            "max": round(float(zr.max()), 2) if len(zr) else None,
        },
        "per_frame": rows,
        "notes": [
            "GT joints are the 25 WebXR joints in world metres; projection uses camera_K and camera_c2w.",
            "WiLoR emits 21 OpenPose joints, so joints are not matched one-by-one: centroid and bbox are compared.",
            "A depth_scale_factor far from 1 means the absolute 3D scale of the reconstruction is unusable as-is.",
        ],
    }
    p = os.path.join(out_dir, f"hand_diag_{args.side}.json")
    with open(p, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_frame"}, indent=2))
    print(f"\n-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
