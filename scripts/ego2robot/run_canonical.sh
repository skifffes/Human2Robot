#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# CANONICAL entry point for the frozen Ego2Robot baseline.
#
#   bash scripts/ego2robot/run_canonical.sh <slot> <episode_id>
#
# Everything that defines the frozen baseline is pinned here so that a fresh
# clone cannot drift from the reported configuration:
#
#   * output root        outputs/ego2robot/canonical/   (must match the report)
#   * input adapter      62.5 -> 25 fps, --out-root canonical
#   * depth              DA3, depth_stride=1  (per-frame, no temporal interpolation)
#   * hand               hand_backend=wilor, hand_det_thresh=0.3 (author default),
#                        WILOR_HANDEDNESS_MODE=detector (patch 0003)
#   * robot              Panda, official bimanual_setup=shoulders (arx.yaml default)
#   * gate               quality_gate.py runs last and its verdict is propagated
#
# Patches that must already be applied to repositories/ego2robot:
#   patches/0001-depth-pose-is_metric-addict.patch
#   patches/0002-wilor-real-focal.patch
#   patches/0003-wilor-handedness.patch
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

SLOT=${1:?slot, e.g. 15}
EID=${2:?episode id, e.g. libero_object/task02/demo_34}
SIDE=${3:-right}

export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PATH="$ROOT/environments/bin:$PATH"
NV="$ROOT/environments/ego2robot/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CPATH="$ROOT/environments/compat/include:$NV/include"
# frozen baseline setting (patch 0003); "screen" reproduces the old behaviour
export WILOR_HANDEDNESS_MODE=detector

PY="$ROOT/environments/ego2robot/bin/python"
V="$ROOT/.venv/bin/python"
SLUG="${SLOT}_$(echo "$EID" | tr '/' '_')"
OUT_ROOT="$ROOT/outputs/ego2robot/canonical"
DEMO="$OUT_ROOT/$SLUG"
LOG="$ROOT/logs/ego2robot/canonical_${SLOT}.log"
mkdir -p "$OUT_ROOT" "$ROOT/logs/ego2robot"
: > "$LOG"

say() { echo "[canonical] $*" | tee -a "$LOG"; }

# ---- 0. sanity: patches applied -------------------------------------------------
say "checking patches"
grep -q "float(focal_length)" repositories/ego2robot/ego2robot/models/wilor_wrapper.py \
  || { say "ERROR: patch 0002 (real focal) not applied"; exit 3; }
grep -q "WILOR_HANDEDNESS_MODE" repositories/ego2robot/ego2robot/models/wilor_wrapper.py \
  || { say "ERROR: patch 0003 (handedness) not applied"; exit 3; }
grep -q "int(bool(result.get(\"is_metric\", 0)))" repositories/ego2robot/ego2robot/processors/depth_pose_processor.py \
  || say "WARN: patch 0001 (is_metric) not detected; depth_pose may crash on write"

# ---- 1. input adapter (into the canonical root, not rgb_only!) -------------------
if [ ! -f "$DEMO/model_input.json" ]; then
  say "adapter 62.5 -> 25 fps"
  "$V" scripts/ego2robot/libe_rgb_dataset.py --episode-id "$EID" --slot "$SLOT" \
      --target-fps 25 --out-root "$OUT_ROOT" >> "$LOG" 2>&1 \
      || { say "adapter FAILED"; exit 1; }
fi

run() {
  local stage=$1; shift
  say "stage: $stage"
  "$PY" scripts/ego2robot/run_stage.py --stage "$stage" --demo-dir "$DEMO" "$@" >> "$LOG" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    say "stage $stage FAILED (rc=$rc)"; tail -5 "$LOG"; exit $rc
  fi
  grep -a "OK stage=" "$LOG" | tail -1 | sed 's/^/[canonical] /'
}

run depth_pose       --set depth_stride=1 da3_process_res=504
run hand             --set hand_backend=wilor hand_det_thresh=0.3
run action           --set robot=Panda
run smoothing        --set robot=Panda
run arm_segmentation
run hand_inpaint     --set robot=Panda
run robot_inpaint    --set robot=Panda robot_pool=[Panda]

# ---- 2. quality gate (fail the episode, not just the script) --------------------
say "quality gate"
BASE_ERR=$(grep -a "BaseSearch.*best_err" "$LOG" | tail -1 | sed -n 's/.*best_err=\([0-9.]*\)m.*/\1/p')
"$V" scripts/ego2robot/quality_gate.py --demo-dir "$DEMO" --side "$SIDE" \
    --stage-log "$LOG" ${BASE_ERR:+--base-err "$BASE_ERR"} 2>&1 | tee -a "$LOG"
GATE=${PIPESTATUS[0]}

if [ "$GATE" -eq 0 ]; then
  say "DONE (PASS) -> $DEMO/video_overlay_Panda_shoulders.mp4"
else
  say "DONE (quality gate FAILED) -> $DEMO (video exists but is marked unusable)"
fi
exit "$GATE"
