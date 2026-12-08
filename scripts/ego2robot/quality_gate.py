#!/usr/bin/env python3
"""Quality gate for an Ego2Robot conversion result.

A stage returning exit code 0 only means "the code ran".  This gate turns the
numbers the pipeline already logs into a pass/fail verdict, so that a batch run
cannot silently produce thousands of well-formed but unusable videos (the
`best_err=9.5342m` case from the Phase-2 logs would have failed here).

Thresholds are taken from the official implementation where it defines one:
  * ``TRACKING_ERROR_THRESHOLD = 0.05 m`` (robot_inpaint/processor.py:63)
  * ``ROBOT_COVERAGE_THRESHOLD  = 0.70``  (robot_inpaint/processor.py:65)
and from a documented choice of our own where it does not (marked "ours").

Usage
-----
    .venv/bin/python scripts/ego2robot/quality_gate.py --demo-dir <dir>
Exit code 0 = PASS, 2 = FAIL.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

# ---- thresholds -------------------------------------------------------------
TRACKING_ERR_MAX = 0.05      # official
BASE_ERR_MAX = 0.05          # ours: base placement must be within 5 cm (official only gates per-frame tracking)
VALID_RATIO_MIN = 0.50       # ours: at least half the frames must carry a robot
VIS_RATIO_MIN = 0.40         # ours: and the robot must actually be visible in them
EE_JUMP_MAX = 0.15           # ours: no single-frame jump above 15 cm (teleport detector)


def read_stage_log(demo: str) -> dict:
    """Pull the numbers out of the sibling stage log if it exists."""
    out = {}
    log = os.path.join(os.path.dirname(os.path.dirname(demo)), "logs")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--base-err", type=float, default=None, help="best_err in metres, if known from the log")
    ap.add_argument("--stage-log", default=None,
                    help="robot_inpaint stage log; valid_rate and best_err are parsed from it")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--side", default="right", choices=["right", "left"])
    args = ap.parse_args()

    demo = os.path.abspath(args.demo_dir)
    checks = []
    td = os.path.join(demo, "training_data_Panda_shoulders.npz")
    mk = os.path.join(demo, "video_overlay_masks_Panda_shoulders.npz")

    import numpy as np

    info = {"demo_dir": demo, "side": args.side}
    REQUIRED = ["training_data_Panda_shoulders.npz", "video_overlay_masks_Panda_shoulders.npz"]
    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(demo, f))]
    if missing:
        info["missing_required"] = missing
        info["verdict"] = "FAIL"
        print("verdict: FAIL")
        print(f"  FAIL missing required artefacts: {', '.join(missing)}")
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(info, f, indent=2)
        return 2
    base_err = args.base_err
    log_valid_rate = None
    if args.stage_log and os.path.exists(args.stage_log):
        import re
        txt = open(args.stage_log, errors="ignore").read()
        m = re.findall(r"valid_rate=([0-9.]+)%", txt)
        if m:
            log_valid_rate = float(m[-1]) / 100.0
            info["valid_rate_from_log"] = round(log_valid_rate, 4)
        b = re.findall(r"best_err=([0-9.]+)m", txt)
        if b and base_err is None:
            base_err = float(b[-1])
    if os.path.exists(td):
        d = np.load(td, allow_pickle=True)
        if log_valid_rate is not None:
            checks.append(("valid_frame_ratio", log_valid_rate, VALID_RATIO_MIN,
                           log_valid_rate >= VALID_RATIO_MIN))
        elif f"valid_{args.side}" in d.files:
            vr = float(np.asarray(d[f"valid_{args.side}"]).mean())
            info["hand_valid_ratio_npz"] = round(vr, 4)
            checks.append(("valid_frame_ratio", vr, VALID_RATIO_MIN, vr >= VALID_RATIO_MIN))
        if f"tracking_error_{args.side}" in d.files:
            te = np.asarray(d[f"tracking_error_{args.side}"], dtype=float)
            te = te[np.isfinite(te)]
            if te.size:
                info["tracking_err_median_m"] = round(float(np.median(te)), 4)
                checks.append(("tracking_err_median", float(np.median(te)), TRACKING_ERR_MAX,
                               float(np.median(te)) <= TRACKING_ERR_MAX))
        if "coverage" in d.files:
            info["coverage_max"] = round(float(np.asarray(d["coverage"]).max()), 4)
        if f"actual_pos_{args.side}" in d.files:
            ee = np.asarray(d[f"actual_pos_{args.side}"], dtype=float)
            if len(ee) > 1:
                step = np.linalg.norm(np.diff(ee, axis=0), axis=1)
                info["ee_jump_max_m"] = round(float(np.nanmax(step)), 4)
                checks.append(("ee_jump_max", float(np.nanmax(step)), EE_JUMP_MAX,
                               float(np.nanmax(step)) <= EE_JUMP_MAX))

    if os.path.exists(mk):
        m = np.load(mk, allow_pickle=True)["mask"].astype(bool)
        if m.ndim == 4:
            m = m[:, 0]
        vis = float(m.reshape(m.shape[0], -1).any(axis=1).mean())
        info["vis_ratio"] = round(vis, 4)
        checks.append(("vis_ratio", vis, VIS_RATIO_MIN, vis >= VIS_RATIO_MIN))

    if base_err is not None:
        info["base_err_m"] = base_err
        checks.append(("base_err", base_err, BASE_ERR_MAX, base_err <= BASE_ERR_MAX))

    EXPECTED = {"valid_frame_ratio", "tracking_err_median", "ee_jump_max", "vis_ratio", "base_err"}
    got = {c[0] for c in checks}
    absent = sorted(EXPECTED - got)
    if absent:
        info["absent_metrics"] = absent
    ok = (not absent) and all(c[3] for c in checks)
    info["checks"] = [{"name": n, "value": round(v, 4), "threshold": t, "pass": bool(p)}
                      for n, v, t, p in checks]
    info["verdict"] = "PASS" if ok else "FAIL"

    if absent:
        print(f"  FAIL metrics not computable: {', '.join(absent)}")
    print(f"verdict: {info['verdict']}")
    for n, v, t, p in checks:
        print(f"  {'OK  ' if p else 'FAIL'} {n:22s} value={v:<10.4f} threshold={t}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(info, f, indent=2)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
