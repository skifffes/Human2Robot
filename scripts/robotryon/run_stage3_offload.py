#!/usr/bin/env python
"""Run the official video stage with diffusers' model CPU offload.

Why this exists: on a 46 GB A40 the LTX-2.5 pipeline itself (transformer_full, bf16) takes
~35.4 GB, and a 94-frame 1024x576 clip needs ~9 GB of activations on top, so
``infer_video.py`` dies with ``CUDA out of memory ... 16.81 MiB free`` right after the weights
load. Nothing about that is algorithmic: diffusers' standard ``enable_model_cpu_offload()``
keeps the transformer on the GPU only while it is running and parks it on the host otherwise.

Everything else is upstream: the config, the caption, ``encode_for_inference`` (which builds and
frees its own text-only pipeline first), ``build_pipeline`` and ``synthesize`` are the official
functions, called in the official order. Only the offload call is added, and it needs accelerate.

  python scripts/robotryon/run_stage3_offload.py --config configs/video/infer.yaml \
      model.base=<LTX dir> model.lora=<ckpt/video> input.episode=<ep> \
      input.keyframes_dir=<kf dir> input.stereo=false output.dir=<out>
"""
from __future__ import annotations

import importlib.util
import os

import torch
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "repositories" / "robotryon"
sys.path.insert(0, str(SRC / "src"))
sys.path.insert(0, str(SRC))


def load_official():
    spec = importlib.util.spec_from_file_location("infer_video", SRC / "scripts" / "infer_video.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_debug() -> None:
    import torch
    import robotryon.video.pipeline as P
    orig = P._to_uint8

    def wrapped(x, views):
        t = torch.as_tensor(x)
        print("[diag] out", tuple(t.shape), "min", float(t.min()), "max", float(t.max()),
              "mean", float(t.mean()), "nan", bool(torch.isnan(t).any()), flush=True)
        u = orig(x, views)
        print("[diag] uint8 mean", float(u.mean()), "max", int(u.max()), flush=True)
        return u
    P._to_uint8 = wrapped


def _install_call_debug() -> None:
    import torch
    from robotryon.video.pipeline import StereoIcLoraPipeline
    orig = StereoIcLoraPipeline.__call__

    def wrapped(self, *a, **kw):
        out = orig(self, *a, **kw)
        t = out[0]
        print("[diag-call] sigmas=%s out=%s nan_frac=%.4f absmax=%.3f"
              % (len(kw.get("sigmas") or []), tuple(t.shape),
                 float(t.float().isnan().float().mean()), float(t.float().abs().max())), flush=True)
        return out
    StereoIcLoraPipeline.__call__ = wrapped


def main() -> int:
    if os.environ.get("ROBOTRYON_DEBUG_CALLS"):
        _install_call_debug()
    if os.environ.get("ROBOTRYON_DEBUG_OUT"):
        _install_debug()
    m = load_official()
    cfg = m.parse_args(m.__doc__)
    groups = m.plan(cfg)[3]
    caption = m.episode_caption(cfg)
    text = m.encode_for_inference([caption], cfg.model.base)[caption]
    from robotryon.video.pipeline import build_pipeline
    pipe = build_pipeline(cfg.model.lora, base=cfg.model.base,
                          transformer_subfolder=cfg.model.transformer_subfolder,
                          views=len(groups[0]),
                          attention_backend=cfg.model.attention_backend,
                          upsample=cfg.two_stage.mode == "upsample",
                          offload=os.environ.get("ROBOTRYON_OFFLOAD", "sequential"),
                          dtype=torch.float32 if os.environ.get("ROBOTRYON_DTYPE") == "fp32" else torch.bfloat16)
    if os.environ.get("ROBOTRYON_NO_DISTILLED"):
        pipe.set_adapters(["iclora"], [1.0])
        print("[stage3] distilled adapter disabled (diagnostic)", flush=True)
    print("[stage3] pipeline built", flush=True)
    m.synthesize(cfg, pipe, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
