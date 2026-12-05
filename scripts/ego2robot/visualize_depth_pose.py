#!/usr/bin/env python3
"""Visualise the outputs of the official ``depth_pose`` stage.

Reads what the official ``DepthPoseProcessor`` wrote into a demo directory:

    depth/000000.npy ...           per-frame metric-relative depth
    cam_extrinsics.npz             R_c2w / t_c2w / frame_indices
    cam_intrinsics.json            K, focal, hfov, vfov

and produces, for the report (§7.5 items 3-4):

    viz/depth_contact_sheet.jpg    5 evenly spaced depth maps, colourised
    viz/rgb_vs_depth.mp4           side-by-side RGB | depth
    viz/camera_trajectory.png      3D camera path + top view + translation/rotation curves
    viz/depth_pose.json            numeric summary

Usage
-----
    python scripts/ego2robot/visualize_depth_pose.py --demo-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os

import av
import numpy as np


def load_frames(video: str):
    with av.open(video) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]


def colorize(d: np.ndarray) -> np.ndarray:
    """Near-plane bright / far-plane dark viridis-ish map, robust 2-98 percentile."""
    d = np.asarray(d, dtype=np.float32)
    lo = float(np.nanpercentile(d, 2))
    hi = float(np.nanpercentile(d, 98))
    n = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    n = 1.0 - n  # near = bright
    r = np.clip(1.6 * n - 0.4, 0, 1)
    g = np.clip(1.6 * n - 0.05, 0, 1) * (1 - np.clip(2.0 * n - 1.2, 0, 1))
    b = np.clip(0.9 - 1.2 * n, 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-dir", required=True)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()

    demo = os.path.abspath(args.demo_dir)
    viz = os.path.join(demo, "viz")
    os.makedirs(viz, exist_ok=True)

    depth_dir = os.path.join(demo, "depth")
    files = sorted(f for f in os.listdir(depth_dir)
                   if f.endswith(".npy") and f[:-4].isdigit())
    depths = [np.load(os.path.join(depth_dir, f)) for f in files]
    n = len(depths)

    video = args.video or os.path.join(demo, "video_L.mp4")
    if not os.path.exists(video):
        video = os.path.join(demo, "episode.mp4")
    frames = load_frames(video) if os.path.exists(video) else []

    extr_path = os.path.join(demo, "cam_extrinsics.npz")
    intr_path = os.path.join(demo, "cam_intrinsics.json")
    ex = np.load(extr_path) if os.path.exists(extr_path) else {}
    intr = json.load(open(intr_path)) if os.path.exists(intr_path) else {}

    summary = {
        "demo_dir": demo,
        "num_depth_frames": n,
        "depth_shape": list(depths[0].shape) if n else None,
        "depth_min": float(min(np.nanmin(d) for d in depths)) if n else None,
        "depth_max": float(max(np.nanmax(d) for d in depths)) if n else None,
        "depth_median_per_frame": [float(np.nanmedian(d)) for d in depths] if n else None,
        "extrinsics_keys": list(ex.keys()) if isinstance(ex, dict) else list(getattr(ex, "files", [])),
        "intrinsics": intr,
    }

    # ---- contact sheet of depth maps ----
    try:
        import cv2
        picks = [int(round(i * (n - 1) / 4)) for i in range(5)] if n >= 5 else list(range(n))
        tiles = [colorize(depths[i]) for i in picks]
        sheet = np.concatenate(tiles, axis=1)
        p_sheet = os.path.join(viz, "depth_contact_sheet.jpg")
        cv2.imwrite(p_sheet, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        summary["depth_contact_sheet"] = "viz/depth_contact_sheet.jpg"
        summary["depth_contact_sheet_picks"] = picks
    except Exception as e:  # noqa: BLE001
        summary["contact_sheet_error"] = f"{type(e).__name__}: {e}"

    # ---- side by side rgb | depth ----
    if frames:
        pairs = min(len(frames), n)
        out = os.path.join(viz, "rgb_vs_depth.mp4")
        h, w = frames[0].shape[:2]
        with av.open(out, "w") as oc:
            st = oc.add_stream("libx264", rate=25)
            st.width, st.height, st.pix_fmt = w * 2, h, "yuv420p"
            st.options = {"crf": "20", "preset": "medium"}
            for i in range(pairs):
                d = depths[i]
                if d.shape != (h, w):
                    from PIL import Image
                    d = np.asarray(Image.fromarray(d.astype(np.float32), mode="F").resize((w, h), Image.BILINEAR))
                canvas = np.concatenate([frames[i], colorize(d)], axis=1)
                f = av.VideoFrame.from_ndarray(canvas, format="rgb24")
                f.pts = i
                for pkt in st.encode(f):
                    oc.mux(pkt)
            for pkt in st.encode(None):
                oc.mux(pkt)
        summary["rgb_vs_depth"] = "viz/rgb_vs_depth.mp4"

    # ---- camera trajectory ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        R = ex["R_c2w"] if "R_c2w" in (ex.files if hasattr(ex, "files") else ex) else None
        t = ex["t_c2w"] if "t_c2w" in (ex.files if hasattr(ex, "files") else ex) else None
        if R is not None and t is not None:
            R = np.asarray(R)
            t = np.asarray(t).reshape(-1, 3)
            fwd = R[:, :3, 2]  # camera +z (OpenCV: looking direction)
            fig = plt.figure(figsize=(14, 4))
            ax = fig.add_subplot(1, 3, 1, projection="3d")
            ax.plot(t[:, 0], t[:, 1], t[:, 2], "-o", ms=2, lw=1)
            ax.quiver(t[:, 0], t[:, 1], t[:, 2], fwd[:, 0], fwd[:, 1], fwd[:, 2],
                      length=0.05, normalize=True, color="r", alpha=0.6)
            ax.set_title("camera trajectory (c2w, m)")
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
            ax2 = fig.add_subplot(1, 3, 2)
            ax2.plot(t[:, 0], t[:, 1], "-o", ms=2)
            ax2.set_title("top view x-y"); ax2.axis("equal"); ax2.grid(alpha=.3)
            ax3 = fig.add_subplot(1, 3, 3)
            ax3.plot(np.linalg.norm(t - t[0], axis=1), label="|t - t0| (m)")
            A = np.einsum("ji,tjk->tik", R[0, :3, :3], R[:, :3, :3])   # R0^T @ R_t
            tr = np.trace(A, axis1=1, axis2=2)
            rel = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
            ax3.plot(rel, label="rotation vs t0 (deg)")
            ax3.legend(fontsize=8); ax3.grid(alpha=.3); ax3.set_title("motion profile")
            fig.tight_layout()
            fig.savefig(os.path.join(viz, "camera_trajectory.png"), dpi=110)
            plt.close(fig)
            summary["camera_trajectory"] = "viz/camera_trajectory.png"
            summary["camera_translation_total_m"] = float(np.linalg.norm(t[-1] - t[0]))
            summary["camera_translation_std_m"] = float(np.linalg.norm(t - t.mean(0), axis=1).mean())
            summary["camera_rotation_total_deg"] = float(rel[-1])
    except Exception as e:  # noqa: BLE001
        summary["trajectory_error"] = f"{type(e).__name__}: {e}"

    with open(os.path.join(viz, "depth_pose.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("depth_median_per_frame", "intrinsics")}, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
