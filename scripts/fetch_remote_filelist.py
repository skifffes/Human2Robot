#!/usr/bin/env python3
"""Fetch the official remote file list (with LFS sha256) for LIBERO-Ego.

Output: datasets/LIBERO-Ego/metadata/remote_filelist.json

The official checksum channel for a Hugging Face repository is the git blob id
(sha1) and, for LFS-tracked blobs, the LFS sha256.  We record both so that the
local copy can be verified byte-for-byte without re-downloading anything.
"""
import argparse
import json
import os
import sys

from huggingface_hub import HfApi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="LIBERO-Ego/LIBERO-Ego")
    ap.add_argument("--out", default="/scratch2/lijh/Human2Robot/datasets/LIBERO-Ego/metadata/remote_filelist.json")
    ap.add_argument("--revision", default=None, help="commit sha or branch; default: current sha")
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    api = HfApi()

    info = api.dataset_info(args.repo_id)
    sha = args.revision or info.sha

    files = []
    total = 0
    for entry in api.list_repo_tree(args.repo_id, repo_type="dataset", revision=sha, recursive=True):
        if getattr(entry, "size", None) is None and not hasattr(entry, "path"):
            continue
        if type(entry).__name__ == "RepoFolder":
            continue
        size = getattr(entry, "size", None) or 0
        lfs = getattr(entry, "lfs", None)
        lfs_sha256 = None
        if lfs is not None:
            lfs_sha256 = lfs.sha256 if hasattr(lfs, "sha256") else (lfs.get("sha256") if isinstance(lfs, dict) else None)
        files.append(
            {
                "path": entry.path,
                "size": size,
                "git_blob_id": getattr(entry, "blob_id", None),
                "lfs_sha256": lfs_sha256,
            }
        )
        total += size

    files.sort(key=lambda x: x["path"])
    payload = {
        "repo_id": args.repo_id,
        "repo_type": "dataset",
        "commit_sha": sha,
        "last_modified": str(getattr(info, "lastModified", "")),
        "license": (info.cardData or {}).get("license"),
        "num_files": len(files),
        "total_bytes": total,
        "files": files,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=1)
    n_lfs = sum(1 for f in files if f["lfs_sha256"])
    print(f"[ok] {len(files)} files, {total/1e9:.4f} GB, {n_lfs} with LFS sha256 -> {args.out}")
    print(f"[ok] commit_sha={sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
