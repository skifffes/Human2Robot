#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# NOTE (Phase 2C): this is the *development* chain -- it writes to rgb_only/ and
# uses depth_stride=8, so it does NOT reproduce the frozen baseline.
# For the canonical Ego2Robot baseline use:
#     bash scripts/ego2robot/run_canonical.sh <slot> <episode_id>
# Kept only as the historical per-stage driver used during development.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Run the FULL Ego2Robot chain on one prepared LIBERO-Ego episode (legacy).
#
#   bash scripts/ego2robot/run_full_chain.sh <slot> <episode_id> [thresh]
#
# Stages (official processors, driven through run_stage.py):
#   depth_pose -> hand -> action -> smoothing -> arm_segmentation
#              -> hand_inpaint -> robot_inpaint
# Idempotent: a stage whose outputs already exist is skipped by the processor.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

SLOT=${1:?slot, e.g. 13}
EID=${2:?episode id, e.g. libero_object/task02/demo_23}
THRESH=${3:-0.3}

export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PATH="$ROOT/environments/bin:$PATH"
NV="$ROOT/environments/ego2robot/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CPATH="$ROOT/environments/compat/include:$NV/include"
PY="$ROOT/environments/ego2robot/bin/python"

SLUG="${SLOT}_$(echo "$EID" | tr '/' '_')"
DEMO="$ROOT/outputs/ego2robot/rgb_only/$SLUG"
mkdir -p "$ROOT/logs/ego2robot"

echo "########## slot $SLOT :: $EID ##########"
if [ ! -f "$DEMO/model_input.json" ]; then
  "$PY" scripts/ego2robot/libe_rgb_dataset.py --episode-id "$EID" --slot "$SLOT" --target-fps 25 \
      >> "$ROOT/logs/ego2robot/adapter_$SLOT.log" 2>&1 || { echo "adapter FAILED"; exit 1; }
fi

run() {
  local stage=$1; shift
  echo "--- $stage ---"
  "$PY" scripts/ego2robot/run_stage.py --stage "$stage" --demo-dir "$DEMO" "$@" \
      >> "$ROOT/logs/ego2robot/chain_${SLOT}_${stage}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "  $stage FAILED (rc=$rc)"; tail -3 "$ROOT/logs/ego2robot/chain_${SLOT}_${stage}.log"; return $rc
  fi
  grep -a "OK stage=" "$ROOT/logs/ego2robot/chain_${SLOT}_${stage}.log" | tail -1
}

run depth_pose --set depth_stride=8 da3_process_res=504 || exit 1
run hand --set hand_backend=wilor hand_det_thresh="$THRESH" || exit 1
run action --set robot=Panda hand_backend=wilor || exit 1
run smoothing --set robot=Panda || exit 1
run arm_segmentation --set robot=Panda || exit 1
run hand_inpaint --set robot=Panda || exit 1
run robot_inpaint --set robot=Panda robot_pool=[Panda] || exit 1

echo "=== $SLUG 完成 ==="
ls "$DEMO" | tr '\n' ' '; echo
