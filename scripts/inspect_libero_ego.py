#!/usr/bin/env python3
"""Inspect the downloaded LIBERO-Ego dataset and build a unified index.

Re-runnable:

    /scratch2/lijh/Human2Robot/.venv/bin/python scripts/inspect_libero_ego.py

Outputs (all inside datasets/LIBERO-Ego/metadata/):
    dataset_summary.json    global statistics + integrity verification results
    manifest.jsonl          one JSON object per episode (the unified index)
    task_statistics.csv     per (suite, task) statistics
    video_stats.csv         per-episode raw video probe results
    integrity_report.json   missing / extra / mismatching / undecodable files
    hdf5_schema.json        actual keys, shapes, dtypes of the annotation files

Nothing is modified inside raw/ -- the official layout is preserved as is.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import av
import h5py
import numpy as np

EP_RE = re.compile(r"^demos/(?P<suite>[^/]+)/(?P<task>task\d+)/(?P<demo>demo_\d+)\.(?P<ext>mp4|hdf5)$")
PROBE_FRAMES = 3  # frame indices actually decoded per video (0, mid, last)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: str, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_job(args):
    rel, path, expected = args
    try:
        actual = sha256_file(path)
    except OSError as e:
        return rel, None, expected, f"read_error: {e}"
    status = "ok" if (expected is None or actual == expected) else "sha256_mismatch"
    return rel, actual, expected, status


def probe_video(path: str) -> dict:
    out = {
        "video_decodable": False,
        "video_error": None,
        "width": None,
        "height": None,
        "fps": None,
        "num_frames_container": None,
        "num_packets": None,
        "duration_seconds_container": None,
        "codec": None,
        "pix_fmt": None,
        "profile": None,
        "bit_rate": None,
        "frames_decoded_ok": 0,
    }
    try:
        with av.open(path) as container:
            if not container.streams.video:
                out["video_error"] = "no video stream"
                return out
            vs = container.streams.video[0]
            out["codec"] = vs.codec_context.name
            out["pix_fmt"] = vs.codec_context.pix_fmt
            out["profile"] = vs.codec_context.profile
            out["width"] = vs.codec_context.width
            out["height"] = vs.codec_context.height
            if vs.average_rate:
                out["fps"] = float(vs.average_rate)
            out["num_frames_container"] = int(vs.frames) if vs.frames else None
            if container.duration:
                out["duration_seconds_container"] = container.duration / 1_000_000.0
            if vs.bit_rate:
                out["bit_rate"] = int(vs.bit_rate)

            # packet count == number of coded frames for H.264 in MP4 (no B reorder
            # duplication), used when the container does not declare nb_frames.
            n_pkt = 0
            for _ in container.demux(vs):
                n_pkt += 1
            out["num_packets"] = n_pkt

        # actually decode a few frames -> proves the bitstream is not corrupt
        with av.open(path) as container:
            vs = container.streams.video[0]
            total = out["num_frames_container"] or out["num_packets"] or 0
            targets = {0, max(total // 2, 0), max(total - 1, 0)} if total else {0}
            seen = 0
            ok = 0
            for frame in container.decode(vs):
                if seen in targets:
                    _ = frame.to_ndarray(format="rgb24")
                    ok += 1
                seen += 1
                if seen > max(targets):
                    break
            out["frames_decoded_ok"] = ok
            if out["num_frames_container"] is None and seen:
                out["num_frames_container"] = seen
        out["video_decodable"] = out["frames_decoded_ok"] > 0
    except Exception as e:  # noqa: BLE001 - report anything as a decode failure
        out["video_error"] = f"{type(e).__name__}: {e}"
    return out


def probe_hdf5(path: str) -> dict:
    out = {"hdf5_readable": False, "hdf5_error": None, "attrs": {}, "arrays": {}}
    try:
        with h5py.File(path, "r") as f:
            for k, v in f.attrs.items():
                if isinstance(v, bytes):
                    v = v.decode("utf-8", "replace")
                elif isinstance(v, np.generic):
                    v = v.item()
                elif isinstance(v, np.ndarray):
                    v = v.tolist()
                out["attrs"][k] = v

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    out["arrays"][name] = {
                        "shape": list(obj.shape),
                        "dtype": str(obj.dtype),
                        "chunks": list(obj.chunks) if obj.chunks else None,
                        "compression": obj.compression,
                    }

            f.visititems(visit)
            # first / last timestamps + hand validity, cheap and useful
            if "camera_K" in f:
                out["camera_K"] = np.round(f["camera_K"][()], 6).tolist()
            if "frames/camera_c2w" in f:
                c2w = f["frames/camera_c2w"]
                out["first_c2w_translation"] = [round(float(x), 6) for x in c2w[0][:3, 3]]
                out["last_c2w_translation"] = [round(float(x), 6) for x in c2w[-1][:3, 3]]
            if "frames/hand_valid" in f:
                hv = f["frames/hand_valid"][()]
                out["hand_valid_fraction"] = [round(float(hv[:, i].mean()), 4) for i in range(hv.shape[1])]
            if "frames/t" in f:
                t = f["frames/t"][()]
                if len(t) > 1:
                    out["dt_seconds_mean"] = round(float(np.diff(t).mean()), 6)
            out["hdf5_readable"] = True
    except Exception as e:  # noqa: BLE001
        out["hdf5_error"] = f"{type(e).__name__}: {e}"
    return out


def episode_job(job):
    rel_h5, rel_mp4, root = job
    h5_path = os.path.join(root, rel_h5)
    mp4_path = os.path.join(root, rel_mp4)
    res = {"rel_hdf5": rel_h5, "rel_mp4": rel_mp4}
    res["hdf5"] = probe_hdf5(h5_path) if os.path.exists(h5_path) else {"hdf5_readable": False, "hdf5_error": "missing"}
    res["video"] = probe_video(mp4_path) if os.path.exists(mp4_path) else {"video_decodable": False, "video_error": "missing"}
    res["size_hdf5"] = os.path.getsize(h5_path) if os.path.exists(h5_path) else None
    res["size_mp4"] = os.path.getsize(mp4_path) if os.path.exists(mp4_path) else None
    return res


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/scratch2/lijh/Human2Robot")
    ap.add_argument("--skip-sha256", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    ROOT = args.root
    DS = os.path.join(ROOT, "datasets", "LIBERO-Ego")
    RAW = os.path.join(DS, "raw")
    META = os.path.join(DS, "metadata")
    os.makedirs(META, exist_ok=True)

    t0 = time.time()
    print(f"[1/7] scanning {RAW}")
    local = {}
    for dirpath, _dirnames, filenames in os.walk(RAW):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, RAW).replace(os.sep, "/")
            if rel.startswith(".cache/"):
                continue
            local[rel] = {"path": p, "size": os.path.getsize(p)}
    print(f"      {len(local)} files, {sum(v['size'] for v in local.values())/1e9:.4f} GB (excluding .cache)")

    # ---------------- remote reference / official checksums -----------------
    remote_path = os.path.join(META, "remote_filelist.json")
    remote = {}
    commit_sha = None
    if os.path.exists(remote_path):
        rj = json.load(open(remote_path))
        commit_sha = rj.get("commit_sha")
        remote = {f["path"]: f for f in rj["files"]}
    print(f"[2/7] remote reference: {len(remote)} files, commit_sha={commit_sha}")

    missing = sorted(set(remote) - set(local))
    extra = sorted(set(local) - set(remote))
    size_mismatch = [
        {"path": p, "local": local[p]["size"], "remote": remote[p]["size"]}
        for p in sorted(set(local) & set(remote))
        if local[p]["size"] != remote[p]["size"]
    ]
    print(f"      missing={len(missing)} extra={len(extra)} size_mismatch={len(size_mismatch)}")

    # ---------------- sha256 verification against official LFS oids --------
    sha_results = {}
    if not args.skip_sha256 and remote:
        print("[3/7] sha256 verification against official LFS oids ...")
        jobs = []
        for p, meta in remote.items():
            if meta.get("lfs_sha256") and p in local:
                jobs.append((p, local[p]["path"], meta["lfs_sha256"]))
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rel, actual, expected, status in ex.map(sha256_job, jobs, chunksize=8):
                sha_results[rel] = {"actual": actual, "expected": expected, "status": status}
        bad = [k for k, v in sha_results.items() if v["status"] != "ok"]
        print(f"      verified={len(sha_results)} failures={len(bad)}")
    else:
        print("[3/7] sha256 verification skipped")

    # ---------------- episode enumeration -----------------------------------
    print("[4/7] probing episodes (hdf5 + video decode) ...")
    episodes = collections.defaultdict(dict)
    for rel in local:
        m = EP_RE.match(rel)
        if m:
            episodes[f"{m['suite']}/{m['task']}/{m['demo']}"][m["ext"]] = rel
    ep_ids = sorted(episodes)
    print(f"      {len(ep_ids)} episode ids")

    jobs = []
    for eid in ep_ids:
        d = episodes[eid]
        jobs.append((d.get("hdf5"), d.get("mp4"), RAW))
    probes = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(episode_job, jobs, chunksize=4):
            probes[res["rel_hdf5"] or res["rel_mp4"]] = res

    # ---------------- official tables --------------------------------------
    tasks = []
    tasks_path = os.path.join(RAW, "tasks.json")
    if os.path.exists(tasks_path):
        tasks = json.load(open(tasks_path))
    task_by_key = {}
    for t in tasks:
        suite = t.get("suite") or t.get("task_suite")
        tid = t.get("task_id", t.get("task"))
        if isinstance(tid, int):
            key = f"{suite}/task{tid:02d}"
        else:
            key = f"{suite}/{tid}"
        task_by_key[key] = t

    man_path = os.path.join(RAW, "manifest.jsonl")
    official = {}
    if os.path.exists(man_path):
        with open(man_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # official manifest.jsonl keys: file, video, suite, task_id, task,
                # language, bddl, n_frames, duration_s, fps
                key = rec.get("file") or rec.get("video") or rec.get("episode_id")
                if key:
                    m = EP_RE.match(key)
                    if m:
                        key = f"{m['suite']}/{m['task']}/{m['demo']}"
                official[str(key)] = rec

    # ---------------- build the unified index ------------------------------
    print("[5/7] building index ...")
    manifest_rows = []
    problems = collections.defaultdict(list)
    for eid in ep_ids:
        d = episodes[eid]
        suite, task, demo = eid.split("/")
        pr = probes.get(d.get("hdf5")) or probes.get(d.get("mp4")) or {}
        h5 = pr.get("hdf5") or {}
        vd = pr.get("video") or {}
        at = h5.get("attrs") or {}
        arr = h5.get("arrays") or {}

        n_frames_h5 = at.get("n_frames")
        if n_frames_h5 is None and "frames/t" in arr:
            n_frames_h5 = arr["frames/t"]["shape"][0]
        fps = at.get("fps")
        duration = at.get("duration")
        if duration is None and n_frames_h5 and fps:
            duration = n_frames_h5 / fps

        n_content = vd.get("num_frames_container")
        n_pkt = vd.get("num_packets")
        img_size = at.get("image_size")
        w = vd.get("width") or (img_size[0] if img_size else None)
        h = vd.get("height") or (img_size[1] if img_size else None)

        instr = at.get("language")
        task_meta = task_by_key.get(f"{suite}/{task}", {})
        if instr is None:
            instr = task_meta.get("language") or task_meta.get("instruction")

        off = official.get(eid, {})
        row = {
            "episode_id": eid,
            "task_suite": suite,
            "suite_name": task_meta.get("suite_name"),
            "task_id": at.get("task_id", int(task[4:]) if task.startswith("task") else None),
            "task_name": task_meta.get("task") or f"{suite}/{task}",
            "instruction": instr,
            "bddl": at.get("bddl") or task_meta.get("bddl"),
            "playing_hand": at.get("acting_hand"),
            "video_path": d.get("mp4"),
            "annotation_path": d.get("hdf5"),
            "width": w,
            "height": h,
            "fps": round(float(fps), 4) if fps else None,
            "num_frames": int(n_frames_h5) if n_frames_h5 else None,
            "num_frames_video": int(n_content) if n_content else None,
            "num_frames_video_packets": int(n_pkt) if n_pkt else None,
            "duration_seconds": round(float(duration), 4) if duration else None,
            "video_codec": vd.get("codec"),
            "video_pix_fmt": vd.get("pix_fmt"),
            "video_bit_rate": vd.get("bit_rate"),
            "hdf5_size_bytes": pr.get("size_hdf5"),
            "mp4_size_bytes": pr.get("size_mp4"),
            "camera_K": h5.get("camera_K"),
            "camera_K_shape": (arr.get("camera_K") or {}).get("shape"),
            "camera_c2w_shape": (arr.get("frames/camera_c2w") or {}).get("shape"),
            "first_c2w_translation": h5.get("first_c2w_translation"),
            "last_c2w_translation": h5.get("last_c2w_translation"),
            "hand_pos_shape": (arr.get("frames/hand_pos") or {}).get("shape"),
            "hand_quat_shape": (arr.get("frames/hand_quat") or {}).get("shape"),
            "hand_valid_fraction": h5.get("hand_valid_fraction"),
            "hdf5_readable": h5.get("hdf5_readable", False),
            "video_decodable": vd.get("video_decodable", False),
            "video_error": vd.get("video_error"),
            "hdf5_error": h5.get("hdf5_error"),
            "official_manifest_n_frames": off.get("n_frames"),
            "official_manifest_duration_s": off.get("duration_s"),
            "valid": True,
        }

        # ---- consistency checks ----
        reasons = []
        if not row["hdf5_readable"]:
            reasons.append(f"hdf5_unreadable:{row['hdf5_error']}")
        if not row["video_decodable"]:
            reasons.append(f"video_undecodable:{row['video_error']}")
        if n_frames_h5 and n_content and int(n_frames_h5) != int(n_content):
            reasons.append(f"frame_count_mismatch(hdf5={n_frames_h5},video={n_content})")
            problems["frame_count_mismatch"].append(eid)
        if fps and vd.get("fps") and abs(float(fps) - float(vd["fps"])) > 0.5:
            problems["fps_mismatch"].append(eid)
        if img_size and vd.get("width") and (int(img_size[0]) != int(vd["width"]) or int(img_size[1]) != int(vd["height"])):
            problems["image_size_mismatch"].append(eid)
        if "camera_c2w" in arr and n_frames_h5 and arr["camera_c2w"]["shape"][0] != int(n_frames_h5):
            problems["c2w_length_mismatch"].append(eid)
            reasons.append("camera_c2w_length_mismatch")
        if off.get("n_frames") and n_frames_h5 and int(off["n_frames"]) != int(n_frames_h5):
            problems["official_manifest_frame_mismatch"].append(eid)
            reasons.append("official_manifest_frame_mismatch")
        row["valid"] = not reasons
        row["invalid_reasons"] = reasons
        manifest_rows.append(row)

    # duplicate detection (by official content hash)
    dup = collections.defaultdict(list)
    for p, meta in remote.items():
        if meta.get("lfs_sha256"):
            dup[meta["lfs_sha256"]].append(p)
    duplicates = {k: v for k, v in dup.items() if len(v) > 1}

    # ---------------- outputs ----------------------------------------------
    print("[6/7] writing outputs ...")
    with open(os.path.join(META, "manifest.jsonl"), "w") as f:
        for row in sorted(manifest_rows, key=lambda r: r["episode_id"]):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # per-task statistics
    by_task = collections.defaultdict(list)
    for row in manifest_rows:
        by_task[(row["task_suite"], row["task_id"])].append(row)
    with open(os.path.join(META, "task_statistics.csv"), "w") as f:
        cols = [
            "task_suite", "task_id", "task_name", "instruction", "num_episodes",
            "num_valid", "total_frames", "total_duration_seconds", "mean_frames",
            "min_frames", "max_frames", "mean_fps", "width", "height",
            "total_bytes",
        ]
        f.write(",".join(cols) + "\n")
        for (suite, tid) in sorted(by_task, key=lambda x: (str(x[0]), str(x[1]))):
            rows = by_task[(suite, tid)]
            fr = [r["num_frames"] for r in rows if r["num_frames"]]
            du = [r["duration_seconds"] for r in rows if r["duration_seconds"]]
            by = sum((r["mp4_size_bytes"] or 0) + (r["hdf5_size_bytes"] or 0) for r in rows)

            def q(v):
                return '"' + str(v).replace('"', "'") + '"'

            f.write(",".join(str(x) for x in [
                suite, tid, q(rows[0]["task_name"]), q(rows[0]["instruction"]),
                len(rows), sum(1 for r in rows if r["valid"]), sum(fr),
                round(sum(du), 3), round(statistics.mean(fr), 2) if fr else "",
                min(fr) if fr else "", max(fr) if fr else "",
                round(statistics.mean([r["fps"] for r in rows if r["fps"]]), 3),
                rows[0]["width"], rows[0]["height"], by,
            ]) + "\n")

    with open(os.path.join(META, "video_stats.csv"), "w") as f:
        cols = ["episode_id", "width", "height", "fps", "num_frames", "num_frames_video",
                "duration_seconds", "video_codec", "video_pix_fmt", "video_bit_rate",
                "mp4_size_bytes", "hdf5_size_bytes", "video_decodable", "valid"]
        f.write(",".join(cols) + "\n")
        for r in sorted(manifest_rows, key=lambda r: r["episode_id"]):
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    # aggregate summary
    all_frames = [r["num_frames"] for r in manifest_rows if r["num_frames"]]
    all_dur = [r["duration_seconds"] for r in manifest_rows if r["duration_seconds"]]
    res_counter = collections.Counter(f"{r['width']}x{r['height']}" for r in manifest_rows)
    fps_counter = collections.Counter(r["fps"] for r in manifest_rows)
    codec_counter = collections.Counter(r["video_codec"] for r in manifest_rows)
    pix_counter = collections.Counter(r["video_pix_fmt"] for r in manifest_rows)
    hand_counter = collections.Counter(str(r["playing_hand"]) for r in manifest_rows)

    schema = {}
    for row in manifest_rows[:1]:
        pass
    # gather union of array schemas from a few hdf5 files
    probe_files = [os.path.join(RAW, r["annotation_path"]) for r in manifest_rows[:5] if r["annotation_path"]]
    union = {}
    attrs_union = {}
    for p in probe_files:
        if not os.path.exists(p):
            continue
        with h5py.File(p, "r") as fh:
            for k, v in fh.attrs.items():
                if isinstance(v, bytes):
                    v = v.decode("utf-8", "replace")
                attrs_union.setdefault(k, v if isinstance(v, (int, float, str, list)) else str(v))

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    union[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
            fh.visititems(visit)
    schema = {"attrs_example": attrs_union, "datasets": union, "source_files": [os.path.basename(p) for p in probe_files]}

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset_root": DS,
        "dataset_name": "LIBERO-Ego",
        "source": {
            "repo_id": "LIBERO-Ego/LIBERO-Ego",
            "repo_type": "dataset",
            "commit_sha": commit_sha,
            "hf_endpoint_used": os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
            "project_page": "https://libero-ego.github.io/",
            "code_repo": "https://github.com/LIBERO-EGO/LIBERO-Ego",
            "license": "CC BY 4.0 (LIBERO tasks/scenes/assets: MIT)",
        },
        "size": {
            "total_bytes": sum(v["size"] for v in local.values()),
            "total_gib": round(sum(v["size"] for v in local.values()) / 2**30, 4),
            "num_files_local": len(local),
            "num_files_remote": len(remote),
            "num_mp4": sum(1 for p in local if p.endswith(".mp4")),
            "num_hdf5": sum(1 for p in local if p.endswith(".hdf5")),
            "num_calibration_json": sum(1 for p in local if p.startswith("calibration/")),
            "num_episodes": len(manifest_rows),
        },
        "tasks": {
            "num_task_suites": len({r["task_suite"] for r in manifest_rows}),
            "num_tasks": len(by_task),
            "episodes_per_task": collections.Counter(len(v) for v in by_task.values()),
            "episodes_per_suite": dict(collections.Counter(r["task_suite"] for r in manifest_rows)),
        },
        "video": {
            "resolutions": dict(res_counter),
            "fps": {str(k): v for k, v in fps_counter.items()},
            "codecs": dict(codec_counter),
            "pix_fmts": dict(pix_counter),
            "total_frames": sum(all_frames),
            "total_duration_seconds": round(sum(all_dur), 2),
            "duration_seconds_min": round(min(all_dur), 3) if all_dur else None,
            "duration_seconds_max": round(max(all_dur), 3) if all_dur else None,
            "duration_seconds_mean": round(statistics.mean(all_dur), 3) if all_dur else None,
            "frames_min": min(all_frames) if all_frames else None,
            "frames_max": max(all_frames) if all_frames else None,
            "frames_mean": round(statistics.mean(all_frames), 2) if all_frames else None,
        },
        "hands": {"playing_hand_distribution": dict(hand_counter)},
        "integrity": {
            "official_commit_sha": commit_sha,
            "files_verified_by_sha256": len(sha_results),
            "sha256_mismatch": [k for k, v in sha_results.items() if v["status"] != "ok"],
            "missing_files": missing,
            "extra_local_files": extra,
            "size_mismatch": size_mismatch,
            "episodes_total": len(manifest_rows),
            "episodes_valid": sum(1 for r in manifest_rows if r["valid"]),
            "episodes_invalid": [r["episode_id"] for r in manifest_rows if not r["valid"]],
            "videos_undecodable": [r["episode_id"] for r in manifest_rows if not r["video_decodable"]],
            "hdf5_unreadable": [r["episode_id"] for r in manifest_rows if not r["hdf5_readable"]],
            "frame_count_mismatch": problems["frame_count_mismatch"],
            "official_manifest_frame_mismatch": problems["official_manifest_frame_mismatch"],
            "fps_mismatch": problems["fps_mismatch"],
            "image_size_mismatch": problems["image_size_mismatch"],
            "c2w_length_mismatch": problems["c2w_length_mismatch"],
            "duplicate_content_groups": duplicates,
            "num_duplicate_groups": len(duplicates),
        },
        "annotation_schema": schema,
        "official_manifest_jsonl_present": os.path.exists(man_path),
        "official_tasks_json_present": os.path.exists(tasks_path),
        "official_manifest_entries": len(official),
        "notes": [
            "Row i of every HDF5 array belongs to image i of the paired mp4.",
            "Poses are in LIBERO world frame (metres); quaternions are (w, x, y, z).",
            "camera_c2w is camera-to-world in OpenCV convention (x right, y down, z forward).",
            "hand_pos/hand_quat are the 25 WebXR joints of the left and right hand: wrist, 4 thumb joints, then 5 joints of each finger base->tip.",
            "This first release does NOT ship per-frame simulator state, the scene model, or robot reference videos; the README says a later release adds them.",
        ],
    }
    with open(os.path.join(META, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(META, "integrity_report.json"), "w") as f:
        json.dump(
            {
                "official_commit_sha": commit_sha,
                "sha256": sha_results,
                "missing": missing,
                "extra": extra,
                "size_mismatch": size_mismatch,
                "problems": {k: v for k, v in problems.items()},
            },
            f, indent=1,
        )
    with open(os.path.join(META, "hdf5_schema.json"), "w") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    print("[7/7] done in %.1f s" % (time.time() - t0))
    print(json.dumps({k: summary[k] for k in ("size", "tasks", "video", "hands")}, indent=2, ensure_ascii=False)[:3000])
    print("integrity:", json.dumps({k: (v if not isinstance(v, list) else f"<{len(v)} items>")
                                    for k, v in summary["integrity"].items()}, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
