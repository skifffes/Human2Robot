#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Run the *working* part of the Ego2Robot pipeline (depth_pose + visualisation)
# on the five fixed smoke-test episodes of Phase 1.
#
# Stages after depth_pose (hand / arm_segmentation / hand_inpaint / robot_inpaint)
# are blocked by model-weight licensing — see docs/phase2_ego2robot_report.md.
# This script is idempotent: already-processed episodes are skipped.
#
#   bash scripts/ego2robot/run_depth_pose_all.sh
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="$ROOT/checkpoints/hf_cache"
export PATH="$ROOT/environments/bin:$PATH"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY="$ROOT/environments/ego2robot/bin/python"
OUT="$ROOT/outputs/ego2robot/rgb_only"
mkdir -p "$ROOT/logs/ego2robot"

# slot | episode_id | what it stresses
EPS=(
  "15|libero_object/task02/demo_34|basic pick-and-place"
  "12|libero_object/task01/demo_17|large camera motion"
  "13|libero_object/task02/demo_23|strong occlusion"
  "14|libero_object/task00/demo_08|hand often out of view"
  "10|libero_goal/task00/demo_11|left hand + drawer"
)

for row in "${EPS[@]}"; do
  IFS='|' read -r slot eid note <<< "$row"
  slug="${slot}_$(echo "$eid" | tr '/' '_')"
  demo="$OUT/$slug"
  echo "=================== slot $slot : $eid ($note) ==================="
  if [ -f "$demo/viz/depth_pose.json" ]; then
    echo "  already done, skip"
    continue
  fi
  # 1) RGB-only whitelist adapter (62.5 -> 25 fps, original untouched)
  "$PY" scripts/ego2robot/libe_rgb_dataset.py --episode-id "$eid" --slot "$slot" \
        --target-fps 25 >> "$ROOT/logs/ego2robot/adapter_$slot.log" 2>&1 || { echo "  adapter FAILED"; continue; }
  # 2) official depth_pose stage
  "$PY" scripts/ego2robot/run_stage.py --stage depth_pose --demo-dir "$demo" \
        --set depth_stride=8 da3_process_res=504 >> "$ROOT/logs/ego2robot/stage_depth_pose_$slot.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "  depth_pose FAILED (rc=$rc)"; continue; fi
  # 3) visualisations
  "$PY" scripts/ego2robot/visualize_depth_pose.py --demo-dir "$demo" >> "$ROOT/logs/ego2robot/viz_$slot.log" 2>&1
  echo "  ok -> $demo"
done

echo
echo "=== summary ==="
for row in "${EPS[@]}"; do
  IFS='|' read -r slot eid note <<< "$row"
  slug="${slot}_$(echo "$eid" | tr '/' '_')"
  f="$OUT/$slug/viz/depth_pose.json"
  if [ -f "$f" ]; then
    "$PY" - "$f" "$slot" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"slot {sys.argv[2]:>2}: frames={d.get('num_depth_frames')} "
      f"depth=[{d.get('depth_min'):.3f},{d.get('depth_max'):.3f}] "
      f"cam_move={d.get('camera_translation_std_m'):.4f} rot={d.get('camera_rotation_total_deg'):.1f}deg "
      f"focal={(d.get('intrinsics') or {}).get('focal', 0):.1f}")
PYEOF
  else
    echo "slot $slot: NOT DONE"
  fi
done
