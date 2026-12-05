#!/usr/bin/env python3
"""Render the Ego2Robot robot assets headlessly with MuJoCo (EGL).

This exercises the rendering half of the official ``robot_inpaint`` stage
(``ego2robot/robot/xml/<robot>/scene.xml`` + ``mujoco.Renderer``) without the
retargeting input, which is blocked upstream (see the report).

Outputs (per robot): RGB, depth and 8-bit mask PNGs + a JSON with scene stats.

Usage
-----
    MUJOCO_GL=egl python scripts/ego2robot/render_robot_scene.py --robots Panda
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.join(PROJECT_ROOT, "repositories", "ego2robot")
XML_ROOT = os.path.join(REPO, "ego2robot", "robot", "xml")
OUT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "env_check", "robot_render")

# robot name -> xml dir (mirrors XML_PATH in processors/robot_inpaint/mujoco_twin_robot.py)
ROBOTS = {
    "Panda": "panda", "Kinova3": "kinova3", "Jaco": "jaco", "IIWA": "kuka_iiwa",
    "UR5e": "universal_robots_ur5e", "FR3": "franka_fr3", "xArm7": "ufactory_xarm7",
}


def render_robot(name: str, xml_dir: str, width: int = 640, height: int = 480, samples: int = 8) -> dict:
    import mujoco
    from PIL import Image

    scene = os.path.join(XML_ROOT, xml_dir, "scene.xml")
    model = mujoco.MjModel.from_xml_path(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # --- frame the whole robot from its geometry bounding box ---
    gx = data.geom_xpos
    pts = gx[np.isfinite(gx).all(axis=1)]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = (lo + hi) / 2.0
    radius = float(np.linalg.norm(hi - lo) / 2.0)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = center
    cam.distance = max(radius * 3.0, 1.2)
    cam.azimuth = 135.0
    cam.elevation = -18.0

    os.makedirs(OUT, exist_ok=True)
    out = {"robot": name, "scene_xml": scene, "nbody": int(model.nbody),
           "ngeom": int(model.ngeom), "nq": int(model.nq), "nu": int(model.nu),
           "bbox_min": lo.round(4).tolist(), "bbox_max": hi.round(4).tolist()}

    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True

    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam)
    seg = renderer.render()
    mask = (seg[..., 0] >= 0).astype(np.uint8) * 255  # any object id = robot

    renderer.disable_segmentation_rendering()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam)
    depth = renderer.render()
    renderer.disable_depth_rendering()
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = False
    renderer.update_scene(data, camera=cam)
    rgb = renderer.render()
    renderer.close()

    p_rgb = os.path.join(OUT, f"{name}_rgb.png")
    p_d = os.path.join(OUT, f"{name}_depth.png")
    p_m = os.path.join(OUT, f"{name}_mask.png")
    Image.fromarray(rgb).save(p_rgb)
    d = depth.copy()
    dm, dM = np.nanmin(d), np.nanmax(d)
    dn = np.clip((d - dm) / max(dM - dm, 1e-6), 0, 1)
    Image.fromarray((255 * (1 - dn)).astype(np.uint8)).save(p_d)
    Image.fromarray(mask).save(p_m)

    out.update({
        "rgb": os.path.relpath(p_rgb, PROJECT_ROOT),
        "depth": os.path.relpath(p_d, PROJECT_ROOT),
        "mask": os.path.relpath(p_m, PROJECT_ROOT),
        "rgb_std": round(float(rgb.std()), 2),
        "mask_coverage": round(float(mask.mean() / 255), 4),
        "depth_range_m": [round(float(dm), 3), round(float(dM), 3)],
        "backend": "MUJOCO_GL=egl headless",
    })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["Panda", "FR3", "UR5e"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = []
    for name in args.robots:
        xml_dir = ROBOTS.get(name)
        if xml_dir is None:
            print(f"skip unknown robot {name}")
            continue
        try:
            r = render_robot(name, xml_dir)
            res.append({"ok": True, **r})
            print(f"[OK ] {name}: rgb_std={r['rgb_std']} mask_coverage={r['mask_coverage']} depth={r['depth_range_m']}")
        except Exception as e:  # noqa: BLE001
            import traceback
            res.append({"ok": False, "robot": name, "error": f"{type(e).__name__}: {e}",
                        "traceback": traceback.format_exc()[-800:]})
            print(f"[FAIL] {name}: {e}")
    with open(os.path.join(OUT, "robot_render.json"), "w") as f:
        json.dump({"robots": res}, f, indent=2)
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
