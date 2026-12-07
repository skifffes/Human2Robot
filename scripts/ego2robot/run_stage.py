#!/usr/bin/env python3
"""Run a single Ego2Robot pipeline stage on one prepared demo directory.

This is a *thin driver around the official code*: it loads ``configs/arx.yaml``
from the upstream repo, applies the overrides needed for LIBERO-Ego, looks the
stage up through the official processor registry
(``ego2robot.pipeline.load_processor_class``) and calls the official
``process_one_demo``.  No algorithm is re-implemented here.

Usage
-----
    python scripts/ego2robot/run_stage.py \
        --stage depth_pose \
        --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34 \
        --set depth_stride=8 da3_process_res=504
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.join(PROJECT_ROOT, "repositories", "ego2robot")
THIRD_PARTY = os.path.join(REPO, "third_party")

# Make the official package importable without installing it.
for p in (REPO, os.path.join(THIRD_PARTY, "depth-anything-3", "src")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _patch_torch_load() -> None:
    """torch >= 2.6 defaults ``torch.load(weights_only=True)``.

    ultralytics 8.1.34 (the version WiLoR pins) calls ``torch.load`` without that
    argument, so loading the official WiLoR hand detector raises
    ``UnpicklingError: Weights only load failed ... PoseModel was not an allowed
    global``.  Every checkpoint this project loads is either an official release
    (WiLoR / SAM 3 / DA3) or one we produced ourselves, and they live on our own
    disk, so restoring the previous default here is the minimal fix -- it touches
    neither torch's defaults globally nor any upstream source file.
    """
    try:
        import functools

        import torch

        if getattr(torch.load, "_liberop2_patched", False):
            return
        orig = torch.load

        @functools.wraps(orig)
        def load(*a, **kw):
            kw.setdefault("weights_only", False)
            return orig(*a, **kw)

        load._liberop2_patched = True
        torch.load = load
    except Exception:  # noqa: BLE001 - never let the shim break a stage
        pass


_patch_torch_load()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="stage name, e.g. depth_pose / hand / arm_segmentation")
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "arx.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="OmegaConf dot-list overrides, e.g. depth_stride=8")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(args.config)

    # LIBERO-Ego defaults: DA3-LARGE (faster than the giant "da3nested"), paths
    # resolved inside the project, no remote VLM, no calibrated cameras.
    out_root = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "rgb_only")
    defaults = [
        "depth_model=da3large",
        f"da3_model_root={os.path.join(THIRD_PARTY, 'depth-anything-3', 'models')}",
        f"da3_model_dir={os.path.join(THIRD_PARTY, 'depth-anything-3', 'models', 'DA3-LARGE-1.1')}",
        f"anyhand_root={os.path.join(THIRD_PARTY, 'AnyHand')}",
        f"wilor_root={os.path.join(THIRD_PARTY, 'WiLoR')}",
        f"sam3_checkpoint={os.path.join(THIRD_PARTY, 'sam3', 'checkpoints', 'sam3', 'sam3.pt')}",
        f"propiante_root={os.path.join(THIRD_PARTY, 'ProPainter')}",
        f"data_root_dir={out_root}",
        f"processed_data_root_dir={out_root}",
        "known_intrinsics=false",
        "dynhamr_enabled=false",
        "render=true",
    ]
    cfg.merge_with_dotlist(defaults + args.set)

    # The upstream driver (scripts/run_pipeline.py) fills these in with
    # cfg.setdefault() before instantiating a processor; BaseProcessor reads them
    # unconditionally, so the same defaults must be applied here.
    for k, v in [
        ("skip_existing", True), ("n_processes", 1), ("da3_process_res", 504),
        ("bimanual_setup", "shoulders"), ("target_hand", "both"), ("constrained_hand", True),
        ("robot", "Panda"), ("gripper", "Robotiq85"), ("robot_pool", ["Panda"]),
        ("output_resolution", 240), ("input_resolution", 1080), ("output_resize", True),
        ("depth_for_overlay", True), ("square", False), ("epic", False), ("debug", False),
        ("verbose", False), ("render", True), ("log_root", "logs"), ("chunk_size", 1000),
        ("processed_data_root_dir", "."), ("data_root_dir", "."), ("demo_name", ""),
        ("camera_intrinsics", ""), ("camera_extrinsics", ""), ("known_intrinsics", False),
        ("depth_stride", 1), ("frame_sampling_method", "all"),
    ]:
        cfg.setdefault(k, v)


    demo_dir = os.path.abspath(args.demo_dir)
    if not os.path.isdir(demo_dir):
        raise SystemExit(f"demo dir not found: {demo_dir}")

    from ego2robot.pipeline import load_processor_class

    cls = load_processor_class(args.stage)
    print(f"[run_stage] stage={args.stage} processor={cls.__name__} demo={demo_dir}", flush=True)

    t0 = time.time()
    proc = cls(cfg)
    proc.process_one_demo(demo_dir)
    dt = time.time() - t0
    close = getattr(proc, "close", None)
    if callable(close):
        close()
    peak_gb = None
    try:
        import torch
        if torch.cuda.is_available():
            peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:  # noqa: BLE001
        pass
    print(f"[run_stage] OK stage={args.stage} elapsed={dt:.1f}s peak_vram_gb={peak_gb}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
