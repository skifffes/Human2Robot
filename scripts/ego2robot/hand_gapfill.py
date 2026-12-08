#!/usr/bin/env python3
"""Fill short detection gaps in hand_data_{side}.npz (post-process, no model).

Why: lowering the YOLO confidence threshold raises recall but also lets in more
false positives, while the official ``_filter_hand_jumps`` removes short segments
entirely.  A short-gap interpolation recovers those 1-5 frame holes between two
trusted detections *without* adding new detections, which is a different
intervention and is therefore measured separately.

What it changes (and does not):
  * only frames that are (a) currently undetected and (b) sandwiched between two
    detected frames at most ``--max-gap`` apart are filled, by linear
    interpolation of kpts_3d / kpts_2d and of the eef rotation (rotvec lerp);
  * ``hand_detected`` is set True for those frames;
  * a side note is written next to the npz recording exactly which frames were
    filled, so the change is auditable and never silently inflates the numbers.

Usage
-----
    .venv/bin/python scripts/ego2robot/hand_gapfill.py --demo-dir <dir> --max-gap 5
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def rotvec_lerp(Ra: np.ndarray, Rb: np.ndarray, alpha: float) -> np.ndarray:
    try:
        from scipy.spatial.transform import Rotation as Rot
        va = Rot.from_matrix(Ra).as_rotvec()
        vb = Rot.from_matrix(Rb).as_rotvec()
        return Rot.from_rotvec((1 - alpha) * va + alpha * vb).as_matrix()
    except Exception:
        return Ra if alpha < 0.5 else Rb


def fill_side(path: str, max_gap: int) -> dict:
    z = np.load(path, allow_pickle=True)
    det = np.asarray(z["hand_detected"]).astype(bool).copy()
    k3 = np.asarray(z["kpts_3d"], dtype=np.float64).copy()
    k2 = np.asarray(z["kpts_2d"], dtype=np.float64).copy()
    rot = np.asarray(z["eef_rot"], dtype=np.float64).copy() if "eef_rot" in z.files else None
    fid = np.asarray(z["frame_indices"]) if "frame_indices" in z.files else np.arange(len(det))

    filled = []
    T = len(det)
    i = 0
    while i < T:
        if not det[i]:
            j = i
            while j < T and not det[j]:
                j += 1
            gap = j - i
            if 0 < gap <= max_gap and i > 0 and j < T and det[i - 1] and det[j]:
                for k in range(i, j):
                    a = (k - (i - 1)) / float(j - (i - 1))
                    k3[k] = (1 - a) * k3[i - 1] + a * k3[j]
                    k2[k] = (1 - a) * k2[i - 1] + a * k2[j]
                    if rot is not None:
                        rot[k] = rotvec_lerp(rot[i - 1], rot[j], a)
                    det[k] = True
                    filled.append(k)
            i = j
        else:
            i += 1

    out = {"hand_detected": det, "kpts_2d": k2.astype(np.float32),
           "kpts_3d": k3.astype(np.float32), "frame_indices": fid}
    if rot is not None:
        out["eef_rot"] = rot.astype(np.float32)
    np.savez_compressed(path, **out)
    return {"path": os.path.basename(path), "frames_total": int(T),
            "detected_before": int(np.sum(np.asarray(z["hand_detected"]).astype(bool))),
            "detected_after": int(det.sum()), "filled_frames": [int(x) for x in filled],
            "filled_count": len(filled)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--max-gap", type=int, default=5)
    args = ap.parse_args()
    hp = os.path.join(os.path.abspath(args.demo_dir), "hand_processor")
    rec = {"max_gap": args.max_gap, "sides": {}}
    for side in ("left", "right"):
        p = os.path.join(hp, f"hand_data_{side}.npz")
        if os.path.exists(p):
            rec["sides"][side] = fill_side(p, args.max_gap)
    with open(os.path.join(hp, "gapfill_record.json"), "w") as f:
        json.dump(rec, f, indent=2)
    for side, r in rec["sides"].items():
        print(f"{side}: {r['detected_before']} -> {r['detected_after']} (+{r['filled_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
