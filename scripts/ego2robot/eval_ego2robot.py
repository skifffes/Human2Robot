#!/usr/bin/env python3
"""Lightweight, general metrics for an Ego2Robot composite (one episode, one config).

Deliberately uses **only cheap, model-free quantities** so that any config can be
scored the same way, and keeps ground truth strictly on the evaluation side.

Metrics
-------
visibility / stability  (no ground truth needed)
  vis_ratio        fraction of frames whose robot mask is non-empty
  vis_flicker      visible<->invisible transitions per 100 frames (lower = steadier)
  mask_cov_mean    mean robot mask coverage over all frames
  ee_jitter        mean |eef_{t+1} - eef_t| in metres (trajectory smoothness)
  ee_jump_max      largest single-frame eef step in metres

contact proxy  (uses ground truth, evaluation only)
  ee_gt_wrist_m    median |rendered eef - GT wrist| in metres (tracking accuracy)
  grip_corr        Pearson r between the commanded gripper width and the GT
                   thumb-tip <-> index-tip distance; a *proxy* for "the gripper
                   closes when the hand pinches", NOT proof of contact

image preservation  (needs the original video and the hand mask)
  bg_psnr_db       PSNR(original, hand-erased) outside the GT hand region
  obj_keep_ratio   fraction of frames where that outside-region PSNR >= 30 dB

Usage
-----
    .venv/bin/python scripts/ego2robot/eval_ego2robot.py \
        --demo-dir outputs/ego2robot/rgb_only_fixed/15_... --episode-id libero_object/task02/demo_34
"""
from __future__ import annotations

import argparse
import json
import os

import av
import h5py
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(PROJECT_ROOT, "datasets", "LIBERO-Ego", "raw")
OUT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "metrics")


def frames_of(path):
    with av.open(path) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--episode-id", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--side", default="right", choices=["left", "right"])
    args = ap.parse_args()

    demo = os.path.abspath(args.demo_dir)
    m = {"tag": args.tag, "episode_id": args.episode_id, "demo_dir": os.path.relpath(demo, PROJECT_ROOT)}

    # ---------- robot mask / visibility ----------
    mk = os.path.join(demo, "video_overlay_masks_Panda_shoulders.npz")
    if os.path.exists(mk):
        mask = np.load(mk, allow_pickle=True)["mask"].astype(bool)
        if mask.ndim == 4:
            mask = mask[:, 0]
        vis = mask.reshape(mask.shape[0], -1).any(axis=1)
        cov = mask.reshape(mask.shape[0], -1).mean(axis=1)
        m["vis_ratio"] = round(float(vis.mean()), 4)
        m["mask_cov_mean"] = round(float(cov.mean()), 5)
        m["vis_flicker_per100"] = round(float(np.abs(np.diff(vis.astype(int))).sum() / len(vis) * 100), 2)

    # ---------- trajectory ----------
    td = os.path.join(demo, "training_data_Panda_shoulders.npz")
    ee = None
    if os.path.exists(td):
        d = np.load(td, allow_pickle=True)
        key = f"actual_pos_{args.side}"
        if key in d.files:
            ee = np.asarray(d[key], dtype=np.float64)
            step = np.linalg.norm(np.diff(ee, axis=0), axis=1)
            m["ee_jitter"] = round(float(step.mean()), 5)
            m["ee_jump_max"] = round(float(step.max()), 5)
        if f"gripper_width_{args.side}" in d.files:
            m["_grip"] = np.asarray(d[f"gripper_width_{args.side}"], dtype=np.float64)
        if f"valid_{args.side}" in d.files:
            m["valid_ratio"] = round(float(np.asarray(d[f"valid_{args.side}"]).mean()), 4)
        if "coverage" in d.files:
            m["coverage_max"] = round(float(np.asarray(d["coverage"]).max()), 4)

    # ---------- ground truth (evaluation only) ----------
    ann = os.path.join(RAW, "demos", *args.episode_id.split("/")) + ".hdf5"
    gt_ok = False
    with h5py.File(ann, "r") as f:
        c2w = f["frames/camera_c2w"][()]
        hp_gt = f["frames/hand_pos"][()]
        K = f["camera_K"][()]
        side_idx = 0 if args.side == "left" else 1
        R, t = c2w[:, :3, :3], c2w[:, :3, 3]
        wrist_w = hp_gt[:, side_idx, 0]                      # (T,3) world metres
        gt_ok = True

    meta = json.load(open(os.path.join(demo, "meta.json")))
    fmap = np.asarray(meta["frame_map_src_index"], dtype=int)

    if ee is not None and gt_ok:
        n = min(len(ee), len(fmap))
        d = np.linalg.norm(ee[:n] - wrist_w[fmap[:n]], axis=1)
        m["ee_gt_wrist_m"] = round(float(np.median(d)), 4)

    grip = m.pop("_grip", None)
    if grip is not None and gt_ok:
        n = min(len(grip), len(fmap))
        wt = hp_gt[fmap[:n], side_idx]
        pinch = np.linalg.norm(wt[:, 4] - wt[:, 9], axis=1)   # thumb tip vs index tip (WebXR)
        if np.std(grip[:n]) > 1e-9 and np.std(pinch) > 1e-9:
            m["grip_corr"] = round(float(np.corrcoef(grip[:n], pinch)[0, 1]), 3)

    # ---------- image preservation ----------
    orig = os.path.join(demo, "video_L.mp4")
    erased = os.path.join(demo, "inpaint_processor", "video_human_inpaint.mp4")
    if os.path.exists(orig) and os.path.exists(erased):
        a = frames_of(orig)
        b = frames_of(erased)
        n = min(len(a), len(b))
        psnrs = []
        for i in range(0, n, max(1, n // 20)):            # sample ~20 frames
            ia, ib = a[i].astype(np.float64), b[i].astype(np.float64)
            s = int(fmap[i])
            pts = hp_gt[s, side_idx]
            pc = (pts - t[s]) @ R[s]
            z = np.maximum(pc[:, 2], 1e-6)
            uv = (K @ pc.T).T
            uv = uv[:, :2] / z[:, None]
            x0, y0 = np.clip(uv.min(0).astype(int) - 30, 0, None)
            x1, y1 = np.clip(uv.max(0).astype(int) + 30, None, np.array([ia.shape[1], ia.shape[0]]))
            keep = np.ones(ia.shape[:2], bool)
            keep[y0:y1, x0:x1] = False
            if keep.sum() < 1000:
                continue
            mse = float(np.mean((ia[keep] - ib[keep]) ** 2))
            psnrs.append(99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse))
        if psnrs:
            m["bg_psnr_db"] = round(float(np.median(psnrs)), 2)
            m["obj_keep_ratio"] = round(float(np.mean(np.array(psnrs) >= 30.0)), 3)

    os.makedirs(OUT, exist_ok=True)
    name = f"{args.tag or 'run'}_{args.episode_id.replace('/', '_')}.json"
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(m, f, indent=2)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
