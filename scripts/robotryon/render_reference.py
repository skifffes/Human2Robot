#!/usr/bin/env python3
"""Render the target embodiment on white -> the reference image RoboTryOn conditions on.

The authors' own ``scripts/make_reference.py`` cuts the robot out of a *real* robot episode
(``video_<view>.mp4`` + ``mask_<view>.mp4`` from ``prepare_robot_episode.py``); we have no
robot-episode footage for the target embodiment, so the reference is rendered from the
embodiment's own MJCF instead — same MuJoCo model, robot geoms only, white background.

Implementation note: MuJoCo's EGL context does not survive creating two ``mj.Renderer``
objects in one process (the second allocation trips ``eglMakeCurrent`` during teardown), so
this script uses **one** renderer and gets the robot mask by rendering the same scene twice
(with and without the robot geoms) instead of calling ``emb.silhouette``.

  python scripts/robotryon/render_reference.py --embodiment configs/robotryon/shadow_ego.yaml \
      --view ego_view --out outputs/robotryon/reference/shadow_ego.png
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embodiment", required=True)
    ap.add_argument("--view", default="ego_view")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--curl", type=float, default=0.6, help="finger curl scale")
    a = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco as mj
    from robotryon.embodiment import load_embodiment
    import PIL.Image as Im

    emb = load_embodiment(a.embodiment)
    model, data = emb.model, emb.data

    # relaxed, slightly curled hand
    q = {j: 0.0 for j in emb.joint_names if j}
    rt = emb.spec.retarget.joints["right"]
    for j, v in zip(rt, [0.5, 0.4, 0.4, 0.4, 0.3, 0.2][: len(rt)]):
        q[j] = float(v) * a.curl
    emb.set_state(q)
    mj.mj_forward(model, data)

    names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
    robot = np.array([n.startswith(tuple(emb.spec.silhouette_bodies)) for n in names])
    pts = np.array([data.body(b).xpos for b in range(model.nbody) if robot[b]])
    center = pts.mean(axis=0)
    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)) + 1e-6)

    renderer = mj.Renderer(model, height=a.height, width=a.width)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = center
    cam.distance = 1.6 * span
    cam.azimuth, cam.elevation = 90.0, -8.0

    def shot(show_robot: bool) -> np.ndarray:
        for g in range(model.ngeom):
            body = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
            visible = body.startswith(tuple(emb.spec.silhouette_bodies))
            model.geom_group[g] = 0 if (visible and show_robot) else 3
        opt = mj.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[0] = 1
        renderer.update_scene(data, camera=cam, scene_option=opt)
        return renderer.render()

    with_robot = shot(True)
    background = shot(False)
    mask = (np.abs(with_robot.astype(np.int16) - background.astype(np.int16)).max(axis=2) > 6)

    out = np.full((a.height, a.width, 3), 255, np.uint8)
    out[mask] = with_robot[mask]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    Im.fromarray(out).save(a.out)
    print("[reference] %s  robot pixels %.1f%%" % (a.out, 100.0 * mask.mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
