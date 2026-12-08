#!/usr/bin/env python3
"""LIBERO-Ego -> Mitty input adapter (RGB only).

Mitty's inference config uses height=224, width=416, sample_n_frames=81, fps=24.
LIBERO-Ego is 640x480 @ 62.5 fps, so this script
  * uniformly samples 81 frames across the WHOLE clip (keeps the task arc; the
    resulting 81/24 = 3.375 s is 1.39x faster than the 4.7 s source),
  * resizes 640x480 -> 416x312 and centre-crops to 416x224 (no anisotropic squash),
  * writes the mp4 plus a .txt caption (task language, no template exists upstream),
  * records the frame mapping / crop / timing in a sidecar json.
"""
import argparse, json, os, sys
import av
import numpy as np

def main():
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

    with av.open(a.video) as c:
        src = [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]
    n_src = len(src)
    idx = np.linspace(0, n_src - 1, a.frames).round().astype(int)

    # resize keeping aspect, then centre-crop
    scale = max(a.width / src[0].shape[1], a.height / src[0].shape[0])
    rh, rw = int(round(src[0].shape[0] * scale)), int(round(src[0].shape[1] * scale))
    y0 = (rh - a.height) // 2
    x0 = (rw - a.width) // 2

    out = os.path.join(a.out_dir, a.name + ".mp4")
    container = av.open(out, mode="w")
    st = container.add_stream("libx264", rate=int(a.fps))
    st.width, st.height, st.pix_fmt = a.width, a.height, "yuv420p"
    st.options = {"crf": "18"}
    for i in idx:
        img = av.VideoFrame.from_image(__import__("PIL.Image", fromlist=["Image"]).fromarray(src[i]))
        img = img.reformat(width=rw, height=rh)
        arr = img.to_ndarray(format="rgb24")[y0:y0 + a.height, x0:x0 + a.width]
        for pkt in st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
            container.mux(pkt)
    for pkt in st.encode():
        container.mux(pkt)
    container.close()

    with open(os.path.join(a.out_dir, a.name + ".txt"), "w") as f:
        f.write(a.caption.strip() + "\n")
    meta = {"source_video": os.path.relpath(a.video), "source_frames": n_src,
            "sampled_frames": a.frames, "frame_map_src_index": idx.tolist(),
            "resize_to": [rw, rh], "crop_xy": [x0, y0], "out_hw": [a.height, a.width],
            "out_fps": a.fps, "caption": a.caption,
            "note": "uniform sampling over the full clip; playback 81/24=3.375 s vs source 4.7 s (1.39x faster)"}
    with open(os.path.join(a.out_dir, a.name + ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[prep] {out}  frames={a.frames}  from {n_src}  {a.width}x{a.height}@{a.fps}")

if __name__ == "__main__":
    main()
