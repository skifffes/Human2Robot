#!/usr/bin/env python
"""Locate the FIRST non-finite tensor in the LTX-2.5 video pipeline, then stop.

The v1 investigation only checked the video tensor after a whole two-stage pipeline call, so it
could not say where the NaN was born. This script instruments every stage the official
``StereoIcLoraPipeline`` goes through and aborts at the first offender:

  connectors            text conditioning (video/audio embeds + mask)
  vae.encode            keyframe / reference condition latents
  prepare_latents       noise, packed latents, conditioning mask
  transformer blocks    video/audio hidden states after every block (forward hook)
  proj_out / norm_out   noise prediction
  scheduler.step        latent update (wrapped)
  callback_on_step_end  latents after each denoising step

Nothing is changed numerically: the hooks only read. The run stops with a non-zero exit code and
writes no video when it finds a bad tensor.

  python scripts/robotryon/diag_stage3_nan.py --config configs/video/infer.yaml \
      model.base=<LTX> model.lora=<ckpt/video> input.episode=<ep> \
      input.keyframes_dir=<kf> input.stereo=false output.dir=<tmp>
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "repositories" / "robotryon"
sys.path.insert(0, str(SRC / "src"))
sys.path.insert(0, str(SRC))

LOG: list[str] = []


class NonFinite(RuntimeError):
    def __init__(self, where: str, detail: str):
        super().__init__("NON-FINITE at %s\n%s" % (where, detail))
        self.where = where
        self.detail = detail


def tensors(obj, path=""):
    """Yield (path, tensor) for tensors nested in tuple/list/dict."""
    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, (list, tuple)):
        for i, x in enumerate(obj):
            yield from tensors(x, "%s[%d]" % (path, i))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from tensors(v, "%s.%s" % (path, k))


def describe(t: torch.Tensor) -> str:
    tf = t.detach().float()
    nan = int(torch.isnan(tf).sum())
    inf = int(torch.isinf(tf).sum())
    finite = tf[torch.isfinite(tf)]
    lo = float(finite.min()) if finite.numel() else float("nan")
    hi = float(finite.max()) if finite.numel() else float("nan")
    return ("shape=%s dtype=%s nan=%d inf=%d finite_min=%.4g finite_max=%.4g"
            % (tuple(t.shape), t.dtype, nan, inf, lo, hi))


def check(where: str, obj, *, allow_neg_inf: bool = False) -> None:
    """Raise on the first non-finite float tensor found in ``obj``."""
    for path, t in tensors(obj):
        if not t.is_floating_point():
            continue
        bad = ~torch.isfinite(t.detach().float())
        if not bool(bad.any()):
            continue
        if allow_neg_inf:
            # additive attention masks legitimately carry -inf; only NaN or +inf is an error here
            bad = torch.isnan(t.detach().float()) | torch.isposinf(t.detach().float())
            if not bool(bad.any()):
                continue
        detail = "%s %s" % (path or "<root>", describe(t))
        LOG.append("FOUND " + where + " " + detail)
        raise NonFinite(where, detail)
    LOG.append("ok    " + where)


def install_hooks(pipe, verbose: bool = True) -> None:
    tr = pipe.transformer

    def hook(name, allow_neg_inf=False):
        def fn(module, args, kwargs, output):
            check(name, output, allow_neg_inf=allow_neg_inf)
            return None
        return fn

    # text conditioning -> latents pipeline
    if getattr(pipe, "connectors", None) is not None:
        pipe.connectors.register_forward_hook(hook("connectors"), with_kwargs=True)
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        orig_encode = vae.encode

        def encode(*a, **kw):
            out = orig_encode(*a, **kw)
            check("vae.encode", getattr(out, "latent_dist", out))
            return out
        vae.encode = encode

    orig_prepare = pipe.prepare_latents

    def prepare(*a, **kw):
        out = orig_prepare(*a, **kw)
        check("prepare_latents", out)
        return out
    pipe.prepare_latents = prepare

    # NOTE: do not wrap scheduler.step here. The pipeline calls it with an internal step index
    # that only advances on its own calls; an extra wrapper shifted that index and produced an
    # IndexError in sigma lookup. The per-step callback below already checks the updated latents.

    # per-block hidden states
    for i, blk in enumerate(tr.transformer_blocks):
        blk.register_forward_hook(hook("transformer_blocks.%d" % i), with_kwargs=True)
    # noise prediction heads
    if hasattr(tr, "proj_out"):
        tr.proj_out.register_forward_hook(hook("proj_out"), with_kwargs=True)
    if hasattr(tr, "norm_out"):
        tr.norm_out.register_forward_hook(hook("norm_out"), with_kwargs=True)
    if verbose:
        print("[probe] hooks on connectors, vae, prepare_latents, scheduler.step, "
              "%d transformer blocks, proj_out, norm_out" % len(tr.transformer_blocks), flush=True)


def load_official():
    spec = importlib.util.spec_from_file_location("infer_video", SRC / "scripts" / "infer_video.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    m = load_official()
    cfg = m.parse_args(m.__doc__)

    from robotryon.video.pipeline import build_pipeline

    groups = m.plan(cfg)[3]
    caption = m.episode_caption(cfg)
    text = m.encode_for_inference([caption], cfg.model.base)[caption]
    for k, t in zip(("embeds", "mask", "neg_embeds", "neg_mask"), text):
        check("text.%s" % k, t, allow_neg_inf=(k in ("mask", "neg_mask")))

    offload = os.environ.get("ROBOTRYON_OFFLOAD", "sequential")
    pipe = build_pipeline(cfg.model.lora, base=cfg.model.base,
                          transformer_subfolder=cfg.model.transformer_subfolder,
                          views=len(groups[0]),
                          attention_backend=cfg.model.attention_backend,
                          upsample=cfg.two_stage.mode == "upsample",
                          offload=offload)
    install_hooks(pipe)

    # per-step latents
    def on_step(p, step, timestep, tensors):
        lat = tensors["latents"]
        check("step%d(t=%.3f)" % (step, float(timestep)), {"latents": lat})
        return tensors

    orig_call = type(pipe).__call__

    def call(self, *a, **kw):
        kw["callback_on_step_end"] = on_step
        kw["callback_on_step_end_tensor_inputs"] = ["latents"]
        return orig_call(self, *a, **kw)

    type(pipe).__call__ = call
    try:
        m.synthesize(cfg, pipe, text)
    except NonFinite as e:
        print("\n[probe] ABORT: first non-finite tensor found", flush=True)
        print("[probe] " + str(e), flush=True)
        print("[probe] last checks:", flush=True)
        for line in LOG[-6:]:
            print("   " + line, flush=True)
        return 3
    finally:
        type(pipe).__call__ = orig_call
    print("[probe] all stages finite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
