#!/usr/bin/env python3
"""Byte-range downloader with per-chunk verification (the merge-safe one).

Pitfall this exists to avoid: concatenating ``.part_*`` files that are *short* because a
worker died silently produces a file of the wrong size (happened twice on hawor.ckpt:
3 164 076 196 vs 3 267 481 572 bytes). This script therefore

  * sizes every chunk before merging and re-requests only the missing tail,
  * retries a chunk up to ``--tries`` times inside the worker,
  * truncates a chunk that is somehow too long,
  * verifies the merged file against the expected size and reports the offending chunks
    instead of silently producing a corrupt checkpoint.

The HF token is read from ``~/.cache/huggingface/token``; it is never printed.

Usage
-----
  python scripts/robotryon/fetch_ranged.py --repo ThunderVVV/HaWoR \
      --path hawor/checkpoints/hawor.ckpt --size 3267481572 \
      --dest repositories/hawor/weights/hawor/checkpoints/hawor.ckpt \
      --workers 8 --chunk 200000000
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import subprocess
import sys
import time

TOKEN_FILE = os.path.expanduser("~/.cache/huggingface/token")


def token() -> str:
    try:
        with open(TOKEN_FILE) as f:
            return f.read().strip()
    except OSError:
        return ""


def chunk_size(path: str) -> int:
    return os.path.getsize(path) if os.path.exists(path) else 0


def fetch_chunk(url: str, part: str, start: int, end: int, tok: str, tries: int) -> tuple:
    want = end - start + 1
    for attempt in range(tries):
        have = chunk_size(part)
        if have > want:                      # defensive: never keep an oversized chunk
            os.truncate(part, want)
            have = want
        if have == want:
            return part, True, want
        cmd = ["curl", "-s", "-L", "--retry", "6", "--retry-delay", "2"]
        if tok:
            cmd += ["-H", "Authorization: Bearer " + tok]
        cmd += ["-r", "%d-%d" % (start + have, end), url]
        with open(part, "ab") as f:
            subprocess.run(cmd, stdout=f, check=False)
        time.sleep(1)
    return part, chunk_size(part) == want, want


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--path", required=True, help="file path inside the repo")
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=200_000_000)
    ap.add_argument("--tries", type=int, default=30)
    a = ap.parse_args()

    if os.path.exists(a.dest) and os.path.getsize(a.dest) == a.size:
        print("[ranged] already complete: %s" % a.dest)
        return 0

    url = "https://huggingface.co/%s/resolve/main/%s" % (a.repo, a.path)
    tok = token()
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)) or ".", exist_ok=True)
    ranges = [(s, min(s + a.chunk - 1, a.size - 1)) for s in range(0, a.size, a.chunk)]
    print("[ranged] %d chunks of %.0f MB" % (len(ranges), a.chunk / 1e6))

    bad = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(fetch_chunk, url, "%s.part_%d" % (a.dest, s), s, e, tok, a.tries)
                for s, e in ranges]
        for f in cf.as_completed(futs):
            part, ok, want = f.result()
            if not ok:
                bad.append((part, chunk_size(part), want))

    if bad:
        print("[ranged] INCOMPLETE chunks:")
        for p, got, want in bad:
            print("   %s  %d/%d" % (p, got, want))
        return 4

    with open(a.dest, "wb") as out:
        for s, _ in ranges:
            with open("%s.part_%d" % (a.dest, s), "rb") as f:
                while True:
                    b = f.read(1 << 25)
                    if not b:
                        break
                    out.write(b)
    got = os.path.getsize(a.dest)
    if got == a.size:
        for s, _ in ranges:
            os.remove("%s.part_%d" % (a.dest, s))
        print("[ranged] OK %s (%d bytes)" % (a.dest, got))
        return 0
    print("[ranged] MERGE MISMATCH %d/%d" % (got, a.size))
    return 5


if __name__ == "__main__":
    sys.exit(main())
