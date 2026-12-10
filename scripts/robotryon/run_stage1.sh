#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# RoboTryOn stage 1 (preprocessing) on one LIBERO-Ego clip, monocular.
#
#   bash scripts/robotryon/run_stage1.sh <view-video.mp4> <episode-name> [caption]
#
# Runs the official preprocessing/prepare_human_clip.py:
#   HaWoR hand reconstruction (its own env, via --hawor_python)
#   -> keyframe selection -> retargeted robot skeleton -> SAM3 masks
# Output: outputs/robotryon/rgb_only/<episode>/episode/
#
# Environment notes (all discovered by running the official code):
#   ffmpeg          the imageio-ffmpeg shim in environments/bin is on PATH
#   TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1  torch 2.6 defaults to weights_only=True and
#                   rejects ultralytics' PoseModel checkpoint
#   ROBOTRYON_ALLOW_ANY_MUJOCO=1        the code asserts mujoco==3.11.0, which does not
#                   exist on PyPI; this is the authors' own escape hatch
#   MUJOCO_GL=egl    off-screen rendering for the silhouette/skeleton
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

VIDEO=$(readlink -f "${1:?input video}")
EP=${2:?episode name, e.g. slot15}
CAPTION=${3:-"pick up the salad dressing and place it in the basket"}
VIEW=${4:-ego_view}

export PATH="$ROOT/environments/bin:$PATH"
export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export ROBOTRYON_ALLOW_ANY_MUJOCO=1
export MUJOCO_GL=egl
export PYTHONPATH="$ROOT/repositories/robotryon:$ROOT/repositories/robotryon/src"

PY="$ROOT/environments/robotryon/bin/python"
HAWOR_PY="$ROOT/environments/hawor/bin/python"
OUT="$ROOT/outputs/robotryon/rgb_only/$EP/episode"
LOG="$ROOT/logs/robotryon/stage1_${EP}.log"
mkdir -p "$ROOT/logs/robotryon" "$(dirname "$OUT")"

for f in "$ROOT/repositories/hawor/weights/hawor/checkpoints/hawor.ckpt" \
         "$ROOT/repositories/hawor/weights/external/detector.pt" \
         "$ROOT/repositories/hawor/_DATA/data/mano/MANO_RIGHT.pkl" \
         "$ROOT/configs/robotryon/shadow_ego.yaml"; do
  [ -s "$f" ] || { echo "[stage1] missing $f" | tee -a "$LOG" >&2; exit 3; }
done

cd "$ROOT/repositories/robotryon" || exit 3
"$PY" -m preprocessing.prepare_human_clip \
  --embodiment "$ROOT/configs/robotryon/shadow_ego.yaml" \
  --video "$VIEW" "$VIDEO" \
  --caption "$CAPTION" \
  --hawor_root "$ROOT/repositories/hawor" \
  --hawor_python "$HAWOR_PY" \
  --object_prompt "${5:-bottle}" \
  --out "$OUT" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "[stage1] exit=$rc  out=$OUT" | tee -a "$LOG"
exit "$rc"
