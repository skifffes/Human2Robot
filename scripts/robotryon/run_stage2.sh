#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# RoboTryOn stage 2 (keyframe translation) on one preprocessed episode.
#
#   bash scripts/robotryon/run_stage2.sh <episode dir> <episode name> [view]
#
# Runs the official scripts/infer_keyframes.py with the official FLUX.2-klein LoRA:
#   model.base   the local FLUX.2-klein-base-9B (the config default is the hub id)
#   checkpoint   checkpoints/robotryon/RoboTryOn/image  (pytorch_lora_weights.safetensors)
#   reference    outputs/robotryon/reference/<embodiment>.png  (rendered, see render_reference.py)
#   views        mono  (LIBERO-Ego is monocular)
# Everything else stays at the upstream defaults from configs/image/infer.yaml:
#   steps 30, guidance_scale 3.5, seed 2024, long_edge 1024, aspect 16:9, crop_anchor bottom.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

EP_DIR=$(readlink -f "${1:?episode dir}")
EP=${2:?episode name}
VIEW=${3:-ego_view}

export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export PYTHONPATH="$ROOT/repositories/robotryon:$ROOT/repositories/robotryon/src"

PY="$ROOT/environments/robotryon/bin/python"
FLUX="$ROOT/checkpoints/robotryon/FLUX.2-klein-base-9B"
CKPT="$ROOT/checkpoints/robotryon/RoboTryOn/image"
REF="$ROOT/outputs/robotryon/reference/shadow_ego.png"
OUT="$ROOT/outputs/robotryon/rgb_only/$EP/keyframes"
LOG="$ROOT/logs/robotryon/stage2_${EP}.log"
mkdir -p "$ROOT/logs/robotryon" "$OUT"

for f in "$FLUX/model_index.json" "$CKPT/pytorch_lora_weights.safetensors" "$REF" "$EP_DIR/keyframes.json"; do
  [ -e "$f" ] || { echo "[stage2] missing $f" | tee -a "$LOG" >&2; exit 3; }
done

cd "$ROOT/repositories/robotryon" || exit 3
"$PY" scripts/infer_keyframes.py --config configs/image/infer.yaml \
  model.base="$FLUX" \
  checkpoint="$CKPT" \
  episodes="[$EP_DIR]" \
  "reference.$VIEW=$REF" \
  output_dir="$OUT" \
  views=mono 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "[stage2] exit=$rc  out=$OUT" | tee -a "$LOG"
exit "$rc"
