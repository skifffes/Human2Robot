#!/usr/bin/env python
"""Run the official video stage with the transformer sharded across several GPUs.

Why this exists: the 22B LTX-2.5 transformer is 35.4 GB in bf16 and the pipeline around it
(connectors 5.9 GB, vae 1.4 GB) does not fit in one 44.3 GiB A40 together with the activations of
an 89-frame 1024x576 clip. ``pipe.to("cuda")`` OOMs; ``enable_sequential_cpu_offload()`` fits but
gives all-NaN latents (see the report); ``device_map="balanced"`` is rejected because the model has
no ``_no_split_modules``. So the transformer blocks are spread by hand over the visible GPUs with
an explicit accelerate device map, which keeps the weights resident and the numerics untouched.

Everything else stays upstream: the config, the caption, ``encode_for_inference``, the LoRA
loading order and ``synthesize`` are the official functions called in the official order.

  python scripts/robotryon/run_stage3_shard.py --config configs/video/infer.yaml \
      model.base=<LTX dir> model.lora=<ckpt/video> input.episode=<ep> \
      input.keyframes_dir=<kf dir> input.stereo=false output.dir=<out>
"""
from __future__ import annotations

import functools
import importlib.util
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "repositories" / "robotryon"
sys.path.insert(0, str(SRC / "src"))
sys.path.insert(0, str(SRC))


def load_official():
    spec = importlib.util.spec_from_file_location("infer_video", SRC / "scripts" / "infer_video.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shard_model(model, gpus: list[int], blocks_per_gpu: int | None = None):
    """Layer-wise model parallelism for the transformer blocks.

    Three details that a naive version gets wrong (all three were hit before):
      * LTX passes the RoPE frequencies as ``tuple[Tensor, Tensor]``; moving only top-level
        tensors leaves cos/sin on the first card and the block dies in ``apply_split``.
        ``accelerate.utils.send_to_device`` recurses into tuple/list/dict, so use that.
      * ``named_children()`` does not include parameters/buffers registered directly on the
        transformer root; those must be moved explicitly.
      * after the last block the video *and* audio hidden states go through norm/modulation
        before ``proj_out``, so the last block's whole output has to come back to the first card.
    """
    from accelerate.utils import send_to_device

    blocks = list(model.transformer_blocks)
    per = blocks_per_gpu or (len(blocks) + len(gpus) - 1) // len(gpus)
    dev0 = torch.device("cuda:%d" % gpus[0])

    def to_dev(mod, args, kwargs, dev):
        return send_to_device(args, dev), send_to_device(kwargs, dev)

    def return_to_primary(mod, args, output):
        return send_to_device(output, dev0)

    # everything that is not a sharded block lives on the first card
    for name, child in model.named_children():
        if name != "transformer_blocks":
            child.to(dev0)
    for _, p in model.named_parameters(recurse=False):
        p.data = p.data.to(dev0)
    for _, b in model.named_buffers(recurse=False):
        b.data = b.data.to(dev0)

    for i, b in enumerate(blocks):
        dev = torch.device("cuda:%d" % gpus[min(i // per, len(gpus) - 1)])
        b.to(dev)
        b.register_forward_pre_hook(functools.partial(to_dev, dev=dev), with_kwargs=True)
    blocks[-1].register_forward_hook(return_to_primary)
    dist = {}
    for i, b in enumerate(blocks):
        dist[str(next(b.parameters()).device)] = dist.get(str(next(b.parameters()).device), 0) + 1
    print("[shard] %d blocks over %s -> %s" % (len(blocks), gpus, dist), flush=True)
    return model


def main() -> int:
    m = load_official()
    cfg = m.parse_args(m.__doc__)

    from robotryon.video.pipeline import build_pipeline

    gpus = [int(g) for g in os.environ.get("ROBOTRYON_SHARD_GPUS", "0,1,2").split(",")]

    groups = m.plan(cfg)[3]
    caption = m.episode_caption(cfg)
    text = m.encode_for_inference([caption], cfg.model.base)[caption]
    torch.cuda.empty_cache()

    # build the official pipeline on the host first (this path is proven: scripts/robotryon's
    # weight scan builds it with device="cpu"), then spread only the transformer over the GPUs
    pipe = build_pipeline(cfg.model.lora, base=cfg.model.base,
                          transformer_subfolder=cfg.model.transformer_subfolder,
                          views=len(groups[0]),
                          attention_backend=cfg.model.attention_backend,
                          upsample=cfg.two_stage.mode == "upsample", device="cpu")
    pipe.transformer = shard_model(pipe.transformer, gpus)

    dev = "cuda:%d" % gpus[0]
    for comp in ("vae", "connectors", "audio_vae", "vocoder", "duration_head"):
        obj = getattr(pipe, comp, None)
        if obj is not None:
            obj.to(dev)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    print("[shard] pipeline ready (%d GPUs)" % len(gpus), flush=True)

    m.synthesize(cfg, pipe, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
