#!/usr/bin/env python3
"""Pick ~20 representative LIBERO-Ego episodes for smoke-testing video translation.

Selection is data-driven: for every episode we compute a few cheap geometric
features from the HDF5 annotation (camera motion amplitude, hand visibility,
hand pixel coverage as an occlusion proxy, episode length) and then take a
stratified sample that covers short pick-and-place, articulated-object
manipulation, long-horizon tasks, strong occlusion and large camera motion.

Original files are never copied: the sample directory only holds relative
symlinks into raw/, so nothing is duplicated on disk.

Outputs:
    datasets/LIBERO-Ego/samples/episodes/<slot>/video.mp4   (symlink)
    datasets/LIBERO-Ego/samples/episodes/<slot>/annotation.hdf5 (symlink)
    datasets/LIBERO-Ego/samples/previews/<slot>.jpg         (5-frame contact sheet)
    datasets/LIBERO-Ego/metadata/smoke_test_20.jsonl
    datasets/LIBERO-Ego/metadata/smoke_test_features.csv
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import av
import h5py
import numpy as np

N_TARGET = 20


def episode_features(job):
    root, video_rel, ann_rel = job
    out = {"camera_trans_std_m": None, "camera_rot_deg_range": None,
           "hand_inview_fraction": None, "hand_pixel_area_mean": None,
           "hand_joint_conf": None, "error": None}
    try:
        with h5py.File(os.path.join(root, ann_rel), "r") as f:
            c2w = f["frames/camera_c2w"][()]          # (T,4,4)
            K = f["camera_K"][()]
            hp = f["frames/hand_pos"][()]             # (T,2,25,3)
            hv = f["frames/hand_valid"][()]           # (T,2)
            W, H = f.attrs.get("image_size", (640, 480))
        # --- camera motion ---
        t = c2w[:, :3, 3]
        out["camera_trans_std_m"] = float(np.linalg.norm(t - t.mean(axis=0), axis=1).mean())
        # relative rotation between first and last frame, degrees
        R0, R1 = c2w[0, :3, :3], c2w[-1, :3, :3]
        Rrel = R0.T @ R1
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rrel) - 1) / 2))))
        out["camera_rot_deg_range"] = float(ang)
        # --- hand projection ---
        T = hp.shape[0]
        inview = np.zeros(T, dtype=bool)
        area = []
        for i in range(T):
            anyin = False
            for side in range(2):
                if not hv[i, side]:
                    continue
                p = (hp[i, side].astype(np.float64) - c2w[i, :3, 3]) @ c2w[i, :3, :3]
                z = p[:, 2]
                if np.any(z <= 1e-6):
                    continue
                uv = p[:, :2] / z[:, None] * np.diag(K)[:2] + K[:2, 2]
                inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (z > 0)
                if inside.any():
                    anyin = True
                    pts = uv[inside]
                    bw = pts[:, 0].max() - pts[:, 0].min()
                    bh = pts[:, 1].max() - pts[:, 1].min()
                    area.append(float(bw * bh) / float(W * H))
            inview[i] = anyin
        out["hand_inview_fraction"] = float(inview.mean())
        out["hand_pixel_area_mean"] = float(np.mean(area)) if area else 0.0
        out["hand_joint_conf"] = float(hv.mean())
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def contact_sheet(video_path, out_path, n=5, tile_w=320):
    frames = []
    with av.open(video_path) as c:
        vs = c.streams.video[0]
        total = int(vs.frames) if vs.frames else None
        if not total:
            total = sum(1 for _ in c.demux(vs))
        idxs = {int(round((total - 1) * i / (n - 1))) for i in range(n)}
        seen = 0
        for frame in c.decode(vs):
            if seen in idxs:
                img = frame.reformat(width=tile_w, height=int(tile_w * frame.height / frame.width))
                frames.append(img.to_image())
                if len(frames) == len(idxs):
                    break
            seen += 1
    if not frames:
        return False
    from PIL import Image, ImageDraw
    w, h = frames[0].size
    sheet = Image.new("RGB", (w * len(frames), h), (0, 0, 0))
    for i, im in enumerate(frames):
        sheet.paste(im.convert("RGB"), (i * w, 0))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path, quality=88)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/scratch2/lijh/Human2Robot")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n", type=int, default=N_TARGET)
    args = ap.parse_args()
    ROOT = args.root
    DS = os.path.join(ROOT, "datasets", "LIBERO-Ego")
    RAW = os.path.join(DS, "raw")
    META = os.path.join(DS, "metadata")
    SAMP = os.path.join(DS, "samples")

    rows = [json.loads(l) for l in open(os.path.join(META, "manifest.jsonl")) if l.strip()]
    print(f"loaded {len(rows)} episodes from manifest")

    print("computing geometric features ...")
    jobs = [(RAW, r["video_path"], r["annotation_path"]) for r in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        feats = list(ex.map(episode_features, jobs, chunksize=8))
    for r, f in zip(rows, feats):
        r["features"] = f

    with open(os.path.join(META, "smoke_test_features.csv"), "w") as f:
        cols = ["episode_id", "task_suite", "duration_seconds", "num_frames",
                "camera_trans_std_m", "camera_rot_deg_range", "hand_inview_fraction",
                "hand_pixel_area_mean", "hand_joint_conf"]
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r["episode_id"] if c == "episode_id" else
                                 r.get(c) if not c.startswith(("camera_", "hand_")) else r["features"].get(c))
                             for c in cols) + "\n")

    # ---------------- stratified selection ----------------
    # 4 LIBERO suites x 5 episodes = 20.  Within each suite we take a fixed set
    # of roles so that the smoke set always covers the same phenomena, and we
    # cap the number of episodes per task at 2 so that as many tasks as possible
    # are represented.
    by_suite = collections.defaultdict(list)
    for r in rows:
        if r.get("features", {}).get("error") is None:
            by_suite[r["task_suite"]].append(r)
    suites = sorted(by_suite)
    per_suite = max(1, args.n // max(1, len(suites)))
    MAX_PER_TASK = 2

    chosen, reasons = [], {}

    def add(r, why):
        if r is None:
            return False
        if r["episode_id"] in {c["episode_id"] for c in chosen}:
            return False
        same_task = [c for c in chosen
                     if c["task_suite"] == r["task_suite"] and c["task_id"] == r["task_id"]]
        if len(same_task) >= MAX_PER_TASK:
            return False
        chosen.append(r)
        reasons[r["episode_id"]] = why
        return True

    for suite in suites:
        pool = by_suite[suite]
        med = statistics.median([r["duration_seconds"] for r in pool])
        roles = [
            (sorted(pool, key=lambda r: -r["duration_seconds"]), "long-horizon (suite max duration)"),
            (sorted(pool, key=lambda r: -r["features"]["camera_trans_std_m"]), "large camera motion (max translation std)"),
            (sorted(pool, key=lambda r: -r["features"]["hand_pixel_area_mean"]), "strong occlusion (max hand pixel coverage)"),
            (sorted(pool, key=lambda r: r["features"]["hand_inview_fraction"]), "hand frequently out of view"),
            (sorted(pool, key=lambda r: abs(r["duration_seconds"] - med)), "typical median-length episode"),
            (sorted(pool, key=lambda r: r["duration_seconds"]), "short / simple episode (suite min duration)"),
        ]
        got = 0
        for order, why in roles:
            if got >= per_suite:
                break
            for cand in order[:12]:
                if got < per_suite and add(cand, why):
                    got += 1
                    break
        # deterministic filler if the task cap blocked some roles
        i = 0
        while got < per_suite and i < len(pool):
            if add(pool[(i * 37 + 11) % len(pool)], "diversity filler"):
                got += 1
            i += 1

    chosen = chosen[: args.n]

    # fill up to args.n if a suite had fewer eligible episodes
    if len(chosen) < args.n:
        for r in sorted(rows, key=lambda r: -r["duration_seconds"]):
            if len(chosen) >= args.n:
                break
            add(r, "extra long-horizon sample")

    # ---------------- materialise ----------------
    ep_dir = os.path.join(SAMP, "episodes")
    prev_dir = os.path.join(SAMP, "previews")
    os.makedirs(ep_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    out_rows, n_prev = [], 0
    for k, r in enumerate(chosen, 1):
        slot = f"{k:02d}_{r['task_suite']}_{r['episode_id'].split('/')[1]}_{r['episode_id'].split('/')[2]}"
        slot_dir = os.path.join(ep_dir, slot)
        os.makedirs(slot_dir, exist_ok=True)
        for link_name, target_rel in (("video.mp4", r["video_path"]), ("annotation.hdf5", r["annotation_path"])):
            link = os.path.join(slot_dir, link_name)
            if os.path.islink(link) or os.path.exists(link):
                os.remove(link)
            os.symlink(os.path.join("../../../raw", target_rel), link)
        prev = os.path.join(prev_dir, slot + ".jpg")
        try:
            ok = contact_sheet(os.path.join(RAW, r["video_path"]), prev)
            n_prev += int(bool(ok))
        except Exception as e:  # noqa: BLE001
            print("preview failed", slot, e)

        f = r["features"]
        out_rows.append({
            "slot": slot,
            "episode_id": r["episode_id"],
            "task_suite": r["task_suite"],
            "task_id": r["task_id"],
            "task_name": r["task_name"],
            "instruction": r["instruction"],
            "playing_hand": r["playing_hand"],
            "video_path": r["video_path"],
            "annotation_path": r["annotation_path"],
            "sample_video_symlink": os.path.relpath(os.path.join(slot_dir, "video.mp4"), DS),
            "sample_annotation_symlink": os.path.relpath(os.path.join(slot_dir, "annotation.hdf5"), DS),
            "preview_image": os.path.relpath(prev, DS),
            "width": r["width"], "height": r["height"], "fps": r["fps"],
            "num_frames": r["num_frames"], "duration_seconds": r["duration_seconds"],
            "features": f,
            "selection_reason": reasons.get(r["episode_id"], ""),
            "valid": r["valid"],
        })

    with open(os.path.join(META, "smoke_test_20.jsonl"), "w") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote {len(out_rows)} episodes -> metadata/smoke_test_20.jsonl, {n_prev} previews")
    print("suites:", dict(collections.Counter(r["task_suite"] for r in out_rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
