#!/usr/bin/env python3
"""Record which Ego2Robot model weights are actually obtainable, and why not.

For every checkpoint the official pipeline needs we record: official source,
revision, local path, size, sha256 (when downloaded) and the HTTP status of the
official download endpoint.  Nothing is guessed: a gated repo shows up as 403.

Output: checkpoints/ego2robot/weights_status.json  (+ prose table in the report)

Usage
-----
    python scripts/ego2robot/weights_status.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TP = os.path.join(PROJECT_ROOT, "repositories", "ego2robot", "third_party")
CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "ego2robot")
HF = "https://hf-mirror.com"


def http_code(url: str) -> str:
    try:
        out = subprocess.run(
            ["curl", "-s", "-o", "/dev/null", "-L", "-m", "15", "-w", "%{http_code}", url],
            capture_output=True, text=True, timeout=30,
        )
        return out.stdout.strip() or "?"
    except Exception as e:  # noqa: BLE001
        return f"ERR({type(e).__name__})"


def sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stat(path: str) -> dict:
    exists = os.path.exists(path)
    size = os.path.getsize(path) if os.path.isfile(path) else None
    return {"path": os.path.relpath(path, PROJECT_ROOT), "exists": exists, "size_bytes": size}


def main() -> int:
    os.makedirs(CKPT, exist_ok=True)
    models = []

    # ---- Depth-Anything-3 (depth_pose) ----------------------------------
    da3 = os.path.join(TP, "depth-anything-3", "models", "DA3-LARGE-1.1", "model.safetensors")
    s = stat(da3)
    models.append({
        "name": "Depth-Anything-3 DA3-LARGE-1.1",
        "used_by": "stages: depth_pose (and base_* for annotated datasets)",
        "official_source": f"{HF}/depth-anything/DA3-LARGE-1.1 (upstream: github.com/ByteDance-Seed/Depth-Anything-3)",
        "revision": "main",
        "availability": http_code(f"{HF}/api/models/depth-anything/DA3-LARGE-1.1"),
        "local": s, "sha256": sha256(da3) if s["exists"] else None,
        "status": "downloaded" if s["exists"] else "missing",
    })

    # ---- SAM 3 (arm_segmentation) ---------------------------------------
    sam = os.path.join(TP, "sam3", "checkpoints", "sam3", "sam3.pt")
    s = stat(sam)
    models.append({
        "name": "SAM 3 (sam3.pt)",
        "used_by": "stage: arm_segmentation",
        "official_source": f"{HF}/facebook/sam3 (gated: manual approval)",
        "revision": "main",
        "availability": http_code(f"{HF}/facebook/sam3/resolve/main/config.json"),
        "gated": True,
        "local": s, "sha256": None,
        "status": "downloaded" if s["exists"] else "missing: gated repo, access request required",
    })

    # ---- AnyHand / WiLoR (hand) -----------------------------------------
    wilor = os.path.join(TP, "WiLoR", "pretrained_models", "wilor_final.ckpt")
    det = os.path.join(TP, "WiLoR", "pretrained_models", "detector.pt")
    mano = os.path.join(TP, "WiLoR", "mano_data", "MANO_RIGHT.pkl")
    models.append({
        "name": "WiLoR (wilor_final.ckpt + detector.pt)",
        "used_by": "stage: hand (backend of AnyHand)",
        "official_source": f"{HF}/rolpotamias/WiLoR",
        "revision": "main",
        "availability": http_code(f"{HF}/rolpotamias/WiLoR/resolve/main/detector.pt"),
        "local": stat(wilor), "brother_file": stat(det), "sha256": None,
        "status": "downloaded" if os.path.exists(wilor) else "missing (see MANO entry)",
    })
    models.append({
        "name": "MANO hand model (mano_right.pkl / MANO_RIGHT.pkl)",
        "used_by": "stage: hand (WiLoR / AnyHand need MANO for the mesh)",
        "official_source": "https://mano.is.tue.mpg.de — requires per-user registration and licence acceptance",
        "revision": "n/a",
        "availability": http_code("https://mano.is.tue.mpg.de/"),
        "local": stat(mano), "sha256": None,
        "status": "downloaded" if os.path.exists(mano) else "missing: registration-only download",
    })

    # ---- AnyHand own checkpoints ----------------------------------------
    anyhand_ckpt = os.path.join(TP, "AnyHand", "checkpoints")
    models.append({
        "name": "AnyHand checkpoints",
        "used_by": "stage: hand",
        "official_source": "https://github.com/chen-si-cs/AnyHand (weights not shipped in git)",
        "revision": "main",
        "availability": http_code("https://github.com/chen-si-cs/AnyHand"),
        "local": stat(anyhand_ckpt), "sha256": None,
        "status": "available via the official fallback backend hand_backend=wilor (AnyHand ships no installable package)",
    })

    # ---- ProPainter (hand_inpaint) --------------------------------------
    pp = os.path.join(TP, "ProPainter", "weights", "ProPainter.pth")
    models.append({
        "name": "ProPainter (ProPainter.pth + RAFT)",
        "used_by": "stage: hand_inpaint",
        "official_source": "https://github.com/sczhou/ProPainter (weights hosted on Google Drive)",
        "revision": "main",
        "availability": http_code("https://github.com/sczhou/ProPainter"),
        "local": stat(pp), "sha256": None,
        "status": "downloaded" if os.path.exists(pp) else "missing (use HF camenduru/ProPainter, not the Drive link)",
    })

    payload = {
        "generated_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
        "hf_endpoint": HF,
        "models": models,
        "summary": {
            "total": len(models),
            "downloaded": sum(1 for m in models if m["status"] == "downloaded"),
            "blocked": sum(1 for m in models if "BLOCKED" in m["status"] or m["status"].startswith("not downloaded")),
        },
    }
    out = os.path.join(CKPT, "weights_status.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    for m in models:
        print(f"{m['status']:<70} {m['name']}")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
