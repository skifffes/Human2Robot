#!/usr/bin/env python3
"""LIBERO-Ego -> Mitty input adapter (RGB only).

Mitty's inference config uses height=224, width=416, sample_n_frames=81, fps=24.
LIBERO-Ego is 640x480 @ 62.5 fps, so this script

  * uniformly samples 81 frames across the WHOLE clip (keeps the task arc),
  * resizes keeping the aspect ratio and centre-crops to 416x224 (no anisotropic
    squash) -- the same crop the comparison script applies to the other methods,
  * writes the mp4 plus a .txt caption (upstream defines no prompt template),
  * records source fps / duration / frame count, the sampling map and the crop
    window in a sidecar json, all measured from the decoded video (nothing hardcoded).

Usage
-----
  python scripts/mitty/prep_input.py --video <mp4> --out-dir <dir> --name <stem> \
      --caption "pick up the salad dressing and place it in the basket"
"""
from __future__ import annotations

import argparse
import json
import os

import av
import numpy as np
import PIL.Image as Im


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=416)
    ap.add_argument("--fps", type=float, default=24.0)
    a = ap.parse_args()

    if not os.path.isfile(a.video):
        raise SystemExit("input video not found: %s" % a.video)
    os.makedirs(a.out_dir, exist_ok=True)

    with av.open(a.video) as c:
        st = c.streams.video[0]
        src_fps = float(st.average_rate) if st.average_rate else 0.0
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(st)]
    n_src = len(frames)
    if n_src < a.frames:
        raise SystemExit(
            "source has %d frames, fewer than the %d Mitty needs" % (n_src, a.frames))

    idx = np.linspace(0, n_src - 1, a.frames).round().astype(int)

    h0, w0 = frames[0].shape[:2]
    scale = max(a.width / w0, a.height / h0)
    rh, rw = int(round(h0 * scale)), int(round(w0 * scale))
    y0 = (rh - a.height) // 2
    x0 = (rw - a.width) // 2

    out = os.path.join(a.out_dir, a.name + ".mp4")
    container = av.open(out, mode="w")
    vstream = container.add_stream("libx264", rate=int(round(a.fps)))
    vstream.width, vstream.height, vstream.pix_fmt = a.width, a.height, "yuv420p"
    vstream.options = {"crf": "18"}
    for i in idx:
        img = Im.fromarray(frames[i]).resize((rw, rh), Im.LANCZOS)
        arr = np.asarray(img)[y0:y0 + a.height, x0:x0 + a.width]
        for pkt in vstream.encode(
                av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")):
            container.mux(pkt)
    for pkt in vstream.encode():
        container.mux(pkt)
    container.close()

    with open(os.path.join(a.out_dir, a.name + ".txt"), "w") as f:
        f.write(a.caption.strip() + "\n")

    src_dur = n_src / src_fps if src_fps else None
    out_dur = a.frames / a.fps
    meta = {
        "source_video": os.path.abspath(a.video),
        "source_frames": n_src,
        "source_fps": round(src_fps, 3),
        "source_duration_s": round(src_dur, 3) if src_dur else None,
        "source_hw": [h0, w0],
        "sampled_frames": a.frames,
        "frame_map_src_index": idx.tolist(),
        "resize_to_hw": [rh, rw],
        "crop_xywh": [x0, y0, a.width, a.height],
        "out_hw": [a.height, a.width],
        "out_fps": a.fps,
        "out_duration_s": round(out_dur, 3),
        "speedup_vs_source": round(src_dur / out_dur, 3) if src_dur else None,
        "caption": a.caption,
        "note": "uniform sampling over the full clip; playback speed differs from the "
                "source by speedup_vs_source, comparisons align by normalised time",
    }
    with open(os.path.join(a.out_dir, a.name + ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[prep] %s  %d -> %d frames  %dx%d@%g  speedup=%.2fx  (source %d frames @ %.1f fps)"
          % (out, n_src, a.frames, a.width, a.height, a.fps,
             meta["speedup_vs_source"] or 1.0, n_src, src_fps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
