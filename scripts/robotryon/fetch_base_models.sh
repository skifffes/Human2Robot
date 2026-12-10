#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Fetch the two gated base models for RoboTryOn on a machine that can only reach
# Hugging Face through the workstation's proxy (SSH reverse tunnel to 7897).
#
#   bash scripts/robotryon/fetch_base_models.sh <tsv> <repo-id> <target-dir> [ranges]
#
# TSV is "<path>\t<size>" from
#   curl https://huggingface.co/api/models/<repo>/tree/main?recursive=true
#
# Why not huggingface_hub: snapshot_download stalls and mis-handles the mirror
# redirect; per-range curl with an auth header is predictable and resumable.
# The token is read from ~/.cache/huggingface/token and never echoed.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

TSV=${1:?tsv}
REPO=${2:?repo id}
DEST=${3:?target dir}
NR=${4:-12}
CHUNK=250000000

TOKEN=$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")
BASE="https://huggingface.co/$REPO/resolve/main"
mkdir -p "$DEST"

while IFS=$'\t' read -r path size; do
  [ -z "${path:-}" ] && continue
  mkdir -p "$(dirname "$DEST/$path")"
  if [ -f "$DEST/$path" ] && [ "$(stat -c%s "$DEST/$path")" = "$size" ]; then
    echo "[skip] $path"; continue
  fi
  echo "[get ] $path ($((size/1048576)) MB)"
  if [ "$size" -lt 20000000 ]; then
    curl -s -L --retry 8 -H "Authorization: Bearer $TOKEN" -C - -o "$DEST/$path" "$BASE/$path" \
      || echo "[fail] $path"
    continue
  fi
  n=$(( (size + CHUNK - 1) / CHUNK ))
  [ "$n" -gt "$NR" ] && n=$NR
  step=$(( (size + n - 1) / n ))
  pids=()
  for i in $(seq 0 $((n-1))); do
    s=$(( i * step )); e=$(( (i+1) * step - 1 )); [ "$e" -ge "$size" ] && e=$(( size - 1 ))
    part="$DEST/$path.part_$s"; want=$(( e - s + 1 ))
    have=0; [ -f "$part" ] && have=$(stat -c%s "$part")
    [ "$have" -ge "$want" ] && continue
    ( curl -s -L --retry 10 --retry-delay 2 -H "Authorization: Bearer $TOKEN" \
        -r "$((s+have))-$e" "$BASE/$path" >> "$part" ) &
    pids+=($!)
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
  # merge
  parts=$(ls "$DEST/$path".part_* 2>/dev/null | sort -t_ -k2 -n)
  if [ -n "$parts" ]; then
    cat $parts > "$DEST/$path"
    got=$(stat -c%s "$DEST/$path")
    if [ "$got" = "$size" ]; then rm -f $parts; echo "[ok  ] $path"; else echo "[BAD ] $path $got/$size"; fi
  fi
done < "$TSV"
echo "[done] $REPO"
