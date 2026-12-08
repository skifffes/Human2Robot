#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# One tuning variant: re-run hand -> (optional gapfill) -> action -> smoothing
# -> robot_inpaint on an already-prepared demo, into outputs/ego2robot/variants/<tag>/
#
#   bash scripts/ego2robot/run_variant.sh <slot> <episode_id> <thresh> <gapfill:0|1> <tag> <gpu>
#
# depth_pose / arm_segmentation / hand_inpaint are NOT re-run: they are computed
# from RGB only and identical across hand-threshold variants, so reusing them keeps
# the comparison fair and the budget small.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

SLOT=${1:?slot}; EID=${2:?episode id}; THRESH=${3:?thresh}; GAP=${4:?0|1}; TAG=${5:?tag}; GPU=${6:-0}

export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=$GPU
export PATH="$ROOT/environments/bin:$PATH"
NV="$ROOT/environments/ego2robot/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CPATH="$ROOT/environments/compat/include:$NV/include"
PY="$ROOT/environments/ego2robot/bin/python"
V="$ROOT/.venv/bin/python"

SRC="$ROOT/outputs/ego2robot/rgb_only/${SLOT}_$(echo "$EID" | tr '/' '_')"
DST="$ROOT/outputs/ego2robot/variants/$TAG/${SLOT}_$(echo "$EID" | tr '/' '_')"
LOG="$ROOT/logs/ego2robot/variant_${TAG}_${SLOT}.log"

if [ ! -d "$SRC" ]; then
  "$PY" scripts/ego2robot/libe_rgb_dataset.py --episode-id "$EID" --slot "$SLOT" --target-fps 25 \
      >> "$ROOT/logs/ego2robot/adapter_$SLOT.log" 2>&1
fi
if [ ! -d "$SRC/depth" ]; then
  "$PY" scripts/ego2robot/run_stage.py --stage depth_pose --demo-dir "$SRC" \
      --set depth_stride=8 da3_process_res=504 >> "$ROOT/logs/ego2robot/base_${SLOT}_depth.log" 2>&1
fi
if [ ! -f "$SRC/segmentation_processor/masks_arm.npy" ]; then
  "$PY" scripts/ego2robot/run_stage.py --stage arm_segmentation --demo-dir "$SRC" \
      >> "$ROOT/logs/ego2robot/base_${SLOT}_seg.log" 2>&1
fi
if [ ! -f "$SRC/inpaint_processor/video_human_inpaint.mp4" ]; then
  "$PY" scripts/ego2robot/run_stage.py --stage hand_inpaint --demo-dir "$SRC" --set robot=Panda \
      >> "$ROOT/logs/ego2robot/base_${SLOT}_inpaint.log" 2>&1
fi

rm -rf "$DST"; mkdir -p "$(dirname "$DST")"
cp -r "$SRC" "$DST"
rm -rf "$DST"/{hand_processor,action_processor,smoothing_processor}
rm -f "$DST"/video_overlay_* "$DST"/training_data_*

{
  echo "##### tag=$TAG slot=$SLOT thresh=$THRESH gapfill=$GAP gpu=$GPU #####"
  "$PY" scripts/ego2robot/run_stage.py --stage hand --demo-dir "$DST" \
      --set hand_backend=wilor hand_det_thresh="$THRESH" || exit 1
  if [ "$GAP" = "1" ]; then
    "$V" scripts/ego2robot/hand_gapfill.py --demo-dir "$DST" --max-gap 5 || exit 1
  fi
  "$PY" scripts/ego2robot/run_stage.py --stage action    --demo-dir "$DST" --set robot=Panda || exit 1
  "$PY" scripts/ego2robot/run_stage.py --stage smoothing --demo-dir "$DST" --set robot=Panda || exit 1
  "$PY" scripts/ego2robot/run_stage.py --stage robot_inpaint --demo-dir "$DST" \
      --set robot=Panda robot_pool=[Panda] || exit 1
  "$V" scripts/ego2robot/eval_ego2robot.py --demo-dir "$DST" --episode-id "$EID" --tag "$TAG" || exit 1
} > "$LOG" 2>&1
echo "[$TAG slot$SLOT] $(grep -a 'valid_rate' "$LOG" | tail -1 | sed 's/.*valid_rate/valid_rate/')"
