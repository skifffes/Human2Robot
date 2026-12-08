#!/usr/bin/env bash
# Build the display artefacts for one episode into <episode>/viz/ so the input
# directory keeps exactly one mp4 (the dataset loader globs *.mp4 there).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
EP=${1:?episode dir name, e.g. slot15}
D="$ROOT/outputs/mitty/rgb_only/$EP"
V="$ROOT/.venv/bin/python"
mkdir -p "$D/viz"
SRC=$(ls "$D"/*_demo_*.mp4 2>/dev/null | head -1)
EGO=$(ls -d "$ROOT"/outputs/ego2robot/canonical/${EP#slot}_*/ 2>/dev/null | head -1)
"$V" scripts/mitty/inspect_output.py --video "$D/infer_samples/batch_0.mp4" --out-dir "$D/viz" --name "$EP" >/dev/null || exit 1
"$V" scripts/mitty/make_compare.py --mitty "$D/infer_samples/batch_0.mp4" \
   --ego-b "${EGO}video_overlay_Panda_shoulders.mp4" --human "$SRC" \
   --out-dir "$D/viz" --name "$EP" || exit 1
echo "[media] $EP done"
