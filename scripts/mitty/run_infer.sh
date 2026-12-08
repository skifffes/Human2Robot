#!/usr/bin/env bash
# Mitty inference on one prepared LIBERO-Ego clip (RGB-only).
#   bash scripts/mitty/run_infer.sh <config.yaml> <ckpt> <tag> [gpu]
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
CFG=$(readlink -f "${1:?config}"); CKPT=$(readlink -f "${2:?ckpt}"); TAG=${3:?tag}; GPU=${4:-0}
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH="$ROOT/repositories/mitty"
export HF_HUB_OFFLINE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="$ROOT/environments/mitty/bin/python"
LOG="$ROOT/logs/mitty/infer_${TAG}.log"
mkdir -p "$ROOT/logs/mitty"

# peak VRAM monitor
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" >> "$ROOT/logs/mitty/vram_${TAG}.txt"; sleep 2; done ) &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

cd repositories/mitty
"$PY" src/wan2_inference_plus.py --config="$CFG" --seed=1234 --ckpt_path="$CKPT" 2>&1 | tee "$LOG"
echo "exit=${PIPESTATUS[0]}"
