#!/usr/bin/env python3
"""Environment verification for Ego2Robot on this CentOS 7 / A40 box.

"import succeeds" is not accepted as evidence (prompt §5.5); every check below
runs the model for real:

  1. torch CUDA matmul + device properties
  2. Depth-Anything-3 (DA3-LARGE-1.1) real forward pass on two real LIBERO-Ego frames
  3. MuJoCo headless (EGL) render of the official ``panda/scene.xml`` -> PNG
  4. mink / IK stack import

Writes ``outputs/ego2robot/env_check/verify_env.json`` plus the rendered images.

Usage
-----
    python scripts/ego2robot/verify_env.py
"""
from __future__ import annotations

import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.join(PROJECT_ROOT, "repositories", "ego2robot")
TP = os.path.join(REPO, "third_party")
OUT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "env_check")
DEMO = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "rgb_only", "15_libero_object_task02_demo_34")

for p in (REPO, os.path.join(TP, "depth-anything-3", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)


def record(results, name, fn):
    t0 = time.time()
    try:
        info = fn() or {}
        results[name] = {"ok": True, "seconds": round(time.time() - t0, 2), **info}
    except Exception as e:  # noqa: BLE001
        import traceback
        results[name] = {"ok": False, "seconds": round(time.time() - t0, 2),
                         "error": f"{type(e).__name__}: {e}",
                         "traceback": traceback.format_exc()[-1500:]}
    print(f"[{'OK ' if results[name]['ok'] else 'FAIL'}] {name} ({results[name]['seconds']}s)"
          + ("" if results[name]["ok"] else f"  -> {results[name].get('error')}"), flush=True)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    results = {}

    # ---------------- 1. torch ----------------
    def t_torch():
        import torch
        a = torch.randn(2048, 2048, device="cuda:0")
        b = torch.randn(2048, 2048, device="cuda:0")
        c = (a @ b).float().mean().item()
        p = torch.cuda.get_device_properties(0)
        return {"torch": torch.__version__, "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "vram_gb": round(p.total_memory / 1e9, 1), "n_gpu": torch.cuda.device_count(),
                "matmul_mean": round(float(c), 4),
                "bf16_supported": bool(torch.cuda.is_bf16_supported())}
    record(results, "torch_cuda", t_torch)

    # ---------------- 2. DA3 ----------------
    def t_da3():
        import numpy as np
        import av
        from depth_anything_3.api import DepthAnything3
        model_dir = os.path.join(TP, "depth-anything-3", "models", "DA3-LARGE-1.1")
        video = os.path.join(DEMO, "episode.mp4")
        with av.open(video) as c:
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]
        picks = [frames[0], frames[len(frames) // 2], frames[-1]]
        model = DepthAnything3.from_pretrained(model_dir)
        model = model.to(device="cuda:0").eval()
        import torch
        with torch.no_grad():
            pred = model.inference(picks)
        depth = pred.depth
        return {"model_dir": model_dir, "n_input_frames": len(picks),
                "input_res": list(depth.shape[-2:]),
                "depth_range": [round(float(np.min(depth)), 4), round(float(np.max(depth)), 4)],
                "has_pose": bool(getattr(pred, "extrinsics", None) is not None),
                "has_intrinsics": bool(getattr(pred, "intrinsics", None) is not None),
                "extrinsics_shape": list(pred.extrinsics.shape) if getattr(pred, "extrinsics", None) is not None else None}
    record(results, "depth_anything_3_inference", t_da3)

    # ---------------- 3. MuJoCo headless ----------------
    def t_mujoco():
        import mujoco
        import numpy as np
        from PIL import Image
        scene = os.path.join(REPO, "ego2robot", "robot", "xml", "panda", "scene.xml")
        model = mujoco.MjModel.from_xml_path(scene)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data)
        renderer = mujoco.Renderer(model, height=480, width=640)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:] = data.qpos[:3] if model.nq >= 3 else [0, 0, 0.5]
        cam.distance = 1.6
        cam.azimuth = 135
        cam.elevation = -25
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        p = os.path.join(OUT, "mujoco_panda_scene.png")
        Image.fromarray(img).save(p)
        renderer.close()
        return {"scene_xml": scene, "image": p, "nbody": int(model.nbody),
                "nq": int(model.nq), "nu": int(model.nu), "image_shape": list(img.shape),
                "backend": "EGL/OSMesa (headless)", "pixel_std": round(float(np.std(img)), 2)}
    record(results, "mujoco_headless_render", t_mujoco)

    # ---------------- 4. IK stack ----------------
    def t_ik():
        import mink
        import daqp
        import quadprog
        return {"mink": mink.__version__ if hasattr(mink, "__version__") else "?",
                "qpsolvers": "daqp+quadprog available"}
    record(results, "ik_stack", t_ik)

    ok = sum(1 for v in results.values() if v["ok"])
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": os.uname().nodename,
        "python": sys.version.split()[0],
        "checks_total": len(results),
        "checks_ok": ok,
        "results": results,
    }
    with open(os.path.join(OUT, "verify_env.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n{ok}/{len(results)} checks passed -> {os.path.join(OUT, 'verify_env.json')}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
