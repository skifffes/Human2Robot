#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Fetch the official RoboTryOn checkpoints (3.98 GB, 7 files) on a machine whose
# only route to Hugging Face is the local HTTP proxy.
#
# The server has no outbound network, so this script is normally run with
#   HTTPS_PROXY=http://127.0.0.1:7897   (SSH reverse tunnel to the workstation)
# and HF_ENDPOINT pointed at hf-mirror: snapshot_download does not survive the
# mirror's redirect ("Distant resource does not seem to be on huggingface.co"),
# hence plain per-file / per-range curl.
#
#   bash scripts/robotryon/fetch_official.sh [<file list tsv>]
#
# The TSV is "<path>\t<size>" per line, produced from the HF API:
#   curl -s "https://huggingface.co/api/models/RyanL22/RoboTryOn/tree/main?recursive=true"
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
LIST=${1:-/tmp/rt_files.tsv}
R="$ROOT/checkpoints/robotryon/RoboTryOn"
BASE="https://hf-mirror.com/RyanL22/RoboTryOn/resolve/main"

[ -f "$LIST" ] || { echo "missing file list: $LIST" >&2; exit 3; }
mkdir -p "$R"
echo "[fetch] list=$LIST target=$R"

# small files: one curl each; large files: split into ~100 MB byte ranges
while IFS=$'\t' read -r path size; do
  [ -z "${path:-}" ] && continue
  mkdir -p "$(dirname "$R/$path")"
  if [ "$size" -lt 20000000 ]; then
    if [ ! -f "$R/$path" ] || [ "$(stat -c%s "$R/$path")" != "$size" ]; then
      curl -s -L --retry 8 -C - -o "$R/$path" "$BASE/$path" || echo "FAIL $path"
    fi
  else
    n=$(( size / 100000000 + 1 )); step=$(( (size + n - 1) / n ))
    for i in $(seq 0 $((n-1))); do
      s=$(( i * step )); e=$(( (i+1) * step - 1 )); [ "$e" -ge "$size" ] && e=$(( size - 1 ))
      ( curl -s -L --retry 8 -r "$s-$e" -o "$R/$path.part_$s" "$BASE/$path" || echo "FAIL $path $s" ) &
    done
  fi
done < "$LIST"
wait
echo "[fetch] downloads done; merge ranges and verify with:"
echo "  .venv/bin/python scripts/mitty/finalize_download.py $R $LIST"
