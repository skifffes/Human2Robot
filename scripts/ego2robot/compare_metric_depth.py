#!/usr/bin/env python3
"""Compare the metric vs relative DA3 checkpoint on one LIBERO-Ego episode.

Motivation: ``DA3-LARGE-1.1`` returns *relative* depth/pose (``is_metric == 0``),
but the downstream ``robot_inpaint`` stage composites the robot using depth, so a
metre-scale depth is needed.  This script checks whether ``DA3METRIC-LARGE``
gives physically plausible metres on a LIBERO-Ego frame, so the problem is
quantified now instead of at the end of the pipeline.

Output: outputs/ego2robot/env_check/da3_metric_compare.json

Usage
-----
    python scripts/ego2robot/compare_metric_depth.py --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.join(PROJECT_ROOT, "repositories", "ego2robot")
TP = os.path.join(REPO, "third_party")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(TP, "depth-anything-3", "src"))

OUT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "env_check")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--n-frames", type=int, default=8)
    args = ap.parse_args()

    import av

    from ego2robot.models.da3_wrapper import DA3Wrapper

    demo = os.path.abspath(args.demo_dir)
    video = os.path.join(demo, "video_L.mp4")
    with av.open(video) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]
    idx = np.linspace(0, len(frames) - 1, args.n_frames).round().astype(int).tolist()
    picks = [frames[i] for i in idx]

    model_root = os.path.join(TP, "depth-anything-3", "models")
    result = {"demo_dir": demo, "frame_indices": idx, "models": {}}

    # ---- relative checkpoint (what the pipeline currently uses) ----
    rel_files = sorted(glob.glob(os.path.join(demo, "depth", "[0-9]" * 6 + ".npy")))
    if rel_files:
        d = np.load(rel_files[len(rel_files) // 2])
        result["models"]["DA3-LARGE-1.1(relative, from stage output)"] = {
            "is_metric": 0,
            "median": float(np.median(d)),
            "p2_p98": [float(np.percentile(d, 2)), float(np.percentile(d, 98))],
            "shape": list(d.shape),
        }

    # ---- metric checkpoint ----
    try:
        w = DA3Wrapper(model_name="da3metric", device="cuda:0", model_root=model_root)
        r = w.predict(picks, process_res=504)
        depth = np.asarray(r["depth"])
        per = [float(np.median(depth[i])) for i in range(depth.shape[0])]
        result["models"]["DA3METRIC-LARGE"] = {
            "is_metric": int(bool(r.get("is_metric"))),
            "median_per_frame": [round(v, 4) for v in per],
            "median_all": round(float(np.median(depth)), 4),
            "p2_p98": [round(float(np.percentile(depth, 2)), 4), round(float(np.percentile(depth, 98)), 4)],
            "shape": list(depth.shape),
            "focal": r.get("focal"),
            "hfov": r.get("hfov"),
            "plausible_metres": bool(0.05 < float(np.median(depth)) < 20.0),
        }
        w.release()
    except Exception as e:  # noqa: BLE001
        import traceback
        result["models"]["DA3METRIC-LARGE"] = {"error": f"{type(e).__name__}: {e}",
                                               "traceback": traceback.format_exc()[-1200:]}

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "da3_metric_compare.json")
    with open(p, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2)[:2500])
    print(f"\n-> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
