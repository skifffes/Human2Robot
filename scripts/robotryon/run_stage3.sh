#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# RoboTryOn stage 3 (video synthesis) on one episode, monocular.
#
#   bash scripts/robotryon/run_stage3.sh <episode dir> <keyframes dir> <episode name>
#
# Official scripts/infer_video.py with the official LTX-2.5 in-context LoRA. Everything else
# stays at the upstream defaults in configs/video/infer.yaml:
#   resolution 1024x576 per view, fps 20, 8 steps + 3 refine steps (two_stage.mode same_res),
#   frames_range [49, 145], seed 0, skeleton flow conditioning, mask_human true.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

EP_DIR=$(readlink -f "${1:?episode dir}")
KF_DIR=$(readlink -f "${2:?stage-2 keyframes dir}")
EP=${3:?episode name}

export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export PYTHONPATH="$ROOT/repositories/robotryon:$ROOT/repositories/robotryon/src"

PY="$ROOT/environments/robotryon/bin/python"
LTX="$ROOT/checkpoints/robotryon/LTX-2.5-Diffusers"
LORA="$ROOT/checkpoints/robotryon/RoboTryOn/video"
OUT="$ROOT/outputs/robotryon/rgb_only/$EP/video"
LOG="$ROOT/logs/robotryon/stage3_${EP}.log"
mkdir -p "$ROOT/logs/robotryon" "$OUT"

for f in "$LTX/model_index.json" "$LTX/transformer_full/config.json" \
         "$LORA/pytorch_lora_weights.safetensors" "$EP_DIR/meta.json"; do
  [ -e "$f" ] || { echo "[stage3] missing $f" | tee -a "$LOG" >&2; exit 3; }
done

cd "$ROOT/repositories/robotryon" || exit 3
"$PY" scripts/infer_video.py --config configs/video/infer.yaml \
  model.base="$LTX" \
  model.lora="$LORA" \
  input.episode="$EP_DIR" \
  input.keyframes_dir="$KF_DIR" \
  input.stereo=false \
  output.dir="$OUT" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "[stage3] exit=$rc  out=$OUT" | tee -a "$LOG"
exit "$rc"
