#!/usr/bin/env python3
"""Verify/merge the range-downloaded Wan2.2 5B shards."""
import glob
import os
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/mitty/base_wan22_ti2v_5b"
LIST = sys.argv[2] if len(sys.argv) > 2 else "/tmp/wan_list.tsv"

want = {}
for line in open(LIST):
    p, s = line.rstrip("\n").split("\t")
    want[p] = int(s)

done = 0
pending = []
for path, size in want.items():
    full = os.path.join(R, path)
    parts = sorted(glob.glob(full + ".part_*"), key=lambda x: int(x.rsplit("_", 1)[1]))
    psum = sum(os.path.getsize(p) for p in parts) if parts else 0
    # a previously merged final file wins over stray re-downloaded parts
    if parts and os.path.exists(full) and os.path.getsize(full) == size:
        for p in parts:
            os.remove(p)
        done += 1
        continue
    if not parts:
        if os.path.exists(full) and os.path.getsize(full) == size:
            done += 1
        else:
            pending.append((path, os.path.getsize(full) if os.path.exists(full) else 0, size))
        continue
    if psum == size:
        with open(full, "wb") as o:
            for p in parts:
                with open(p, "rb") as f:
                    while True:
                        b = f.read(1 << 25)
                        if not b:
                            break
                        o.write(b)
        if os.path.getsize(full) == size:
            for p in parts:
                os.remove(p)
            done += 1
            print("MERGED " + path)
        else:
            print("BAD " + path)
    else:
        pending.append((path, psum, size))

for p, got, size in pending:
    print("WAIT %s %d/%d MB" % (p, got >> 20, size >> 20))
print("complete %d/%d" % (done, len(want)))
