#!/usr/bin/env python3
"""Is the YOLO confidence threshold actually a lever on this data?

The 0.3/0.2/0.15 sweep produced *identical* downstream results, so before
concluding "the threshold does not matter" we check the detector directly:
run WiLoR's YOLO detector on the same frames at several confidences and record how
many boxes pass, per frame.  Flat counts across confidences = the rendered MANO hand
is either detected with high confidence or not at all, i.e. there is no borderline
population for the threshold to recover.

Usage
-----
    python scripts/ego2robot/probe_detector_conf.py --demo-dir <dir> --frames 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WILOR = os.path.join(PROJECT_ROOT, "repositories", "ego2robot", "third_party", "WiLoR")
sys.path.insert(0, WILOR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_stage import _patch_torch_load  # noqa: E402

_patch_torch_load()

CONFS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def main() -> int:
    import av
    import cv2
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    demo = os.path.abspath(args.demo_dir)
    vid = os.path.join(demo, "video_L.mp4")
    with av.open(vid) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]
    idx = np.linspace(0, len(frames) - 1, args.frames).round().astype(int).tolist()

    os.chdir(WILOR)
    det = YOLO(os.path.join(WILOR, "pretrained_models", "detector.pt"))

    counts = {c: 0 for c in CONFS}
    per_frame = []
    for i in idx:
        bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
        row = {"frame": int(i)}
        for conf in CONFS:
            r = det(bgr, conf=conf, verbose=False)[0]
            n = int(len(r.boxes))
            cs = [round(float(x), 3) for x in r.boxes.conf.cpu().numpy()] if n else []
            counts[conf] += n
            row[f"n@{conf}"] = n
            if conf == CONFS[0] and cs:
                row["max_conf"] = max(cs)
        per_frame.append(row)

    res = {
        "demo_dir": os.path.relpath(demo, PROJECT_ROOT),
        "frames_probed": len(idx),
        "total_boxes_by_conf": {str(k): v for k, v in counts.items()},
        "frames_with_box_by_conf": {str(c): int(sum(1 for r in per_frame if r[f'n@{c}'] > 0)) for c in CONFS},
        "per_frame": per_frame,
        "note": "flat counts across confidences => no borderline detections to recover; "
                "the shortfall is missed detections, not a threshold cut",
    }
    out = args.out or os.path.join(demo, "detector_conf_probe.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "per_frame"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
