#!/usr/bin/env python3
"""LIBERO-Ego  ->  Ego2Robot input adapter (strict RGB-only).

This is the *only* place where LIBERO-Ego metadata is read.  It implements the
whitelist required by ``configs/dataset_libero_ego.json:rgb_only_policy``:

    allowed   : episode_id, video path, language instruction, width, height,
                fps, num_frames, duration
    forbidden : frames/hand_pos, frames/hand_quat, frames/hand_radius,
                frames/hand_valid, camera_K, frames/camera_c2w,
                calibration/*.json, simulator state, object poses

The adapter never opens the HDF5 annotation files.  It asserts that the record
it emits contains no forbidden key, so a geometry leak fails loudly instead of
silently improving the numbers.

Video handling (prompt §7.3):
  * the original mp4 under datasets/.../raw is left untouched;
  * a derived clip is written at ``--target-fps`` (default 25) keeping the real
    play time: output frame k is taken from source frame round(k*fps_src/fps_dst);
  * the frame mapping, resize / pad / crop parameters are all written to
    ``meta.json`` so every derived pixel is traceable to a source frame;
  * aspect ratio is preserved (no crop, no pad, no resize by default).

Usage
-----
    .venv/bin/python scripts/ego2robot/libe_rgb_dataset.py \
        --episode-id libero_object/task02/demo_34 --slot 15 --target-fps 25
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import av
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS_ROOT = os.path.join(PROJECT_ROOT, "datasets", "LIBERO-Ego")
RAW_ROOT = os.path.join(DS_ROOT, "raw")
META_DIR = os.path.join(DS_ROOT, "metadata")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot", "rgb_only")

# Fields an RGB-only method may see.  Everything else from the manifest is dropped.
ALLOWED_FIELDS = ("episode_id", "task_suite", "instruction", "width", "height", "fps", "num_frames", "duration_seconds")
# Anything matching these must never reach the model.
FORBIDDEN_TOKENS = ("hand_pos", "hand_quat", "hand_radius", "hand_valid", "camera_K", "camera_c2w", "calibration")


def assert_no_forbidden_tokens(obj, where: str, skip_keys=()) -> None:
    """Fail loudly if any geometry key name appears in a payload."""
    blob = json.dumps(obj, ensure_ascii=False).lower()
    for tok in FORBIDDEN_TOKENS:
        if tok.lower() in blob:
            raise RuntimeError(f"[rgb-only] forbidden geometry field '{tok}' leaked into {where}")


def assert_whitelist(record: dict, where: str) -> None:
    """Strict: the model-facing record may only contain whitelisted fields."""
    assert_no_forbidden_tokens(record, where)
    for k in record:
        if k not in ALLOWED_FIELDS and k not in ("slot", "video", "instruction"):
            raise RuntimeError(f"[rgb-only] unexpected field '{k}' in {where}")


def load_episode(episode_id: str) -> dict:
    path = os.path.join(META_DIR, "manifest.jsonl")
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["episode_id"] == episode_id:
                return row
    raise SystemExit(f"episode not found in manifest: {episode_id}")


def decode_all(path: str):
    with av.open(path) as c:
        vs = c.streams.video[0]
        fps = float(vs.average_rate) if vs.average_rate else 30.0
        frames = [fr.to_ndarray(format="rgb24") for fr in c.decode(vs)]
    return frames, fps


def write_video(path: str, frames, fps: float, crf: int = 18) -> None:
    if not frames:
        raise ValueError("no frames to write")
    from fractions import Fraction
    h, w = frames[0].shape[:2]
    with av.open(path, "w") as out:
        vs = out.add_stream("libx264", rate=Fraction(str(fps)))
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.options = {"crf": str(crf), "preset": "medium"}
        for i, arr in enumerate(frames):
            f = av.VideoFrame.from_ndarray(arr, format="rgb24")
            f.pts = i
            for pkt in vs.encode(f):
                out.mux(pkt)
        for pkt in vs.encode(None):
            out.mux(pkt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-id", required=True)
    ap.add_argument("--slot", default=None, help="smoke-test slot number, only used for the output dir name")
    ap.add_argument("--target-fps", type=float, default=25.0)
    ap.add_argument("--out-root", default=OUT_ROOT)
    args = ap.parse_args()

    row = load_episode(args.episode_id)

    # ---- whitelist projection --------------------------------------------
    rec = {k: row.get(k) for k in ALLOWED_FIELDS}
    rec["episode_id"] = row["episode_id"]
    assert_whitelist({k: v for k, v in rec.items() if v is not None and k in ALLOWED_FIELDS}, "input record")

    slug = (args.slot + "_" if args.slot else "") + args.episode_id.replace("/", "_")
    demo_dir = os.path.join(args.out_root, slug)
    os.makedirs(demo_dir, exist_ok=True)

    src = os.path.join(RAW_ROOT, row["video_path"])
    frames, fps_src = decode_all(src)

    # ---- temporal down-sampling, real time preserved ----------------------
    if abs(fps_src - args.target_fps) < 1e-6:
        idx = list(range(len(frames)))
    else:
        step = fps_src / args.target_fps
        n_out = int(np.floor((len(frames) - 1) / step)) + 1
        idx = [int(round(k * step)) for k in range(n_out)]
        idx = [min(i, len(frames) - 1) for i in idx]
    frames_out = [frames[i] for i in idx]

    dst = os.path.join(demo_dir, "episode.mp4")
    write_video(dst, frames_out, args.target_fps)

    # instruction file (language conditioning is allowed)
    with open(os.path.join(demo_dir, "instruction.txt"), "w") as f:
        f.write((rec.get("instruction") or "").strip() + "\n")

    meta = {
        "adapter": "scripts/ego2robot/libe_rgb_dataset.py",
        "input_policy": "rgb_only_whitelist",
        "episode_id": rec["episode_id"],
        "slot": args.slot,
        "instruction": rec.get("instruction"),
        "source": {
            "path_relative_to_dataset_root": row["video_path"],
            "fps": fps_src,
            "num_frames": len(frames),
            "width": row["width"],
            "height": row["height"],
        },
        "derived": {
            "path": "episode.mp4",
            "fps": args.target_fps,
            "num_frames": len(frames_out),
            "width": frames_out[0].shape[1],
            "height": frames_out[0].shape[0],
            "duration_seconds": len(frames_out) / args.target_fps,
            "codec": "libx264",
            "crf": 18,
        },
        "resize": None, "pad": None, "crop": None,
        "time_base": "out_frame k  <->  src_frame round(k * fps_src / fps_dst); real play time preserved",
        "frame_map_src_index": idx,
        "fields_used": sorted([k for k in rec if k != "source_video_path"]),
        "fields_never_opened": ["HDF5 annotation (all of it)", "camera intrinsics",
                                "per-frame camera pose", "hand keypoints / quaternions / radii",
                                "calibration json", "simulator state", "object poses"],
    }
    # meta.json is provenance only; it must not carry geometry *values*, but the
    # name list above is intentional documentation, so it is excluded here.
    assert_no_forbidden_tokens({k: v for k, v in meta.items() if k != "fields_never_opened"}, "meta.json")
    with open(os.path.join(demo_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # ---- the only record any model is allowed to read ----------------------
    model_input = {
        "episode_id": rec["episode_id"],
        "slot": args.slot,
        "instruction": rec.get("instruction"),
        "video": "episode.mp4",
        "fps": args.target_fps,
        "num_frames": len(frames_out),
        "width": frames_out[0].shape[1],
        "height": frames_out[0].shape[0],
        "duration_seconds": round(len(frames_out) / args.target_fps, 4),
    }
    assert_whitelist({k: v for k, v in model_input.items() if k != "video"}, "model_input.json")
    with open(os.path.join(demo_dir, "model_input.json"), "w") as f:
        json.dump(model_input, f, indent=2, ensure_ascii=False)

    print(f"[adapter] {rec['episode_id']}")
    print(f"  src : {len(frames)} frames @ {fps_src} fps -> {len(frames_out)} frames @ {args.target_fps} fps")
    print(f"  out : {demo_dir}")
    print(f"  instruction: {rec.get('instruction')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
