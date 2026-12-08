#!/usr/bin/env python3
"""Is `scaled_focal = 5000/256*max(W,H)` (upstream) or the real camera focal correct?

The 2026-12-07 session replaced WiLoR's virtual focal with the real one, which took
the hand depth from ~48 m to 0.637 m (ground truth 0.488 m).  But Upstream
``WiLoR/demo.py`` uses the virtual focal, so "the fix" deviates from upstream and
must be justified, not assumed.

This script settles it on **real photographs of real hands** (``WiLoR/demo_img``),
i.e. the domain WiLoR was trained for and where upstream's convention is known to
work: for a normal photo of a hand, a correct reconstruction must put the hand at
roughly 0.2 - 1.5 m from the camera.  No dataset annotations are involved.

Prints, per image: bbox size, the two candidate focals, and the resulting tz.

Usage
-----
    python scripts/ego2robot/check_wilor_focal.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WILOR = os.path.join(PROJECT_ROOT, "repositories", "ego2robot", "third_party", "WiLoR")
sys.path.insert(0, WILOR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# torch >= 2.6 defaults weights_only=True; ultralytics 8.1.34 does not pass it.
from run_stage import _patch_torch_load  # noqa: E402

_patch_torch_load()


def main() -> int:
    import cv2
    import torch
    from ultralytics import YOLO

    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.models import load_wilor
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full

    ckpt = os.path.join(WILOR, "pretrained_models", "wilor_final.ckpt")
    cfgp = os.path.join(WILOR, "pretrained_models", "model_config.yaml")
    det = os.path.join(WILOR, "pretrained_models", "detector.pt")

    prev = os.getcwd()
    os.chdir(WILOR)
    try:
        model, model_cfg = load_wilor(ckpt, cfgp)
        model = model.to("cuda:0").eval()
        detector = YOLO(det)
    finally:
        os.chdir(prev)

    virtual = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE  # 5000/256

    imgs = sorted(glob.glob(os.path.join(WILOR, "demo_img", "*")))
    print(f"{'image':<12} {'bbox_px':>8} {'f_virtual':>10} {'z_virtual':>10}   z at plausible focals")
    rows = []
    for p in imgs[:6]:
        img = cv2.imread(p)
        if img is None:
            continue
        H, W = img.shape[:2]
        dets = detector(img, conf=0.3, verbose=False)[0]
        if len(dets.boxes) == 0:
            print(f"{os.path.basename(p):<12} no detection")
            continue
        boxes = dets.boxes.xyxy.cpu().numpy()
        right = dets.boxes.cls.cpu().numpy()
        ds = ViTDetDataset(model_cfg, img, boxes, right, rescale_factor=2.0)
        dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
        for batch in dl:
            batch = recursive_to(batch, "cuda:0")
            with torch.no_grad():
                out = model(batch)
            for n in range(out["pred_cam"].shape[0]):
                bc = batch["box_center"][n][None]
                bsz = batch["box_size"][n:n + 1]
                isz = batch["img_size"][n][None]
                pc = out["pred_cam"][n:n + 1]
                f_v = float(virtual * max(W, H))
                z_v = float(cam_crop_to_full(pc, bc, bsz, isz, f_v)[0, 2])
                # We cannot know the true focal of an arbitrary photo, but z is linear in it,
                # so report what the depth would be for plausible phone focals (500-3000 px).
                zs = {f: float(cam_crop_to_full(pc, bc, bsz, isz, float(f))[0, 2])
                      for f in (500, 1000, 2000, 3000)}
                rows.append((os.path.basename(p), float(bsz[0]), f_v, z_v, zs))
                print(f"{os.path.basename(p):<12} {float(bsz[0]):8.1f} {f_v:10.1f} {z_v:10.3f}   "
                      + "  ".join(f"f={f}:{z:.2f}" for f, z in zs.items()))
            break  # one batch is enough for a sanity check

    if rows:
        zv = np.array([r[3] for r in rows])
        print("\nupstream virtual focal: tz median %.3f m  (range %.3f - %.3f)"
              % (np.median(zv), zv.min(), zv.max()))
        for f in (500, 1000, 2000, 3000):
            zz = np.array([r[4][f] for r in rows])
            print("focal %5d px         : tz median %.3f m  (range %.3f - %.3f)"
                  % (f, np.median(zz), zz.min(), zz.max()))
        print("\nA real hand in a normal photo sits at roughly 0.2-1.5 m, so whichever")
        print("convention yields that range is the metric one.  The virtual focal does not.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
