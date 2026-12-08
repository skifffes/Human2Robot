#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Mitty inference on one prepared LIBERO-Ego clip (RGB-only), with a run ID,
# per-run logs, real exit-code propagation and per-run resource accounting.
#
#   bash scripts/mitty/run_infer.sh <config.yaml> <ckpt> <tag> [gpu]
#
# The script refuses to start unless the tree is the frozen upstream plus the
# documented patch:
#   upstream showlab/Mitty @ e41e3784f819e39e05616040bc635426bddb0581
#   patch    patches/0101-mitty-inference-bf16.patch   (dtype only, 2 lines)
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)

# Usage:  run_infer.sh <episode|config.yaml> <ckpt|-> <tag|-> [gpu]
#   episode       slot13 / slot14 / slot15  -> config rendered from
#                 configs/mitty/inference.tmpl.yaml into logs/mitty/config_<run>.yaml
#   config.yaml   an existing config is used as-is (legacy path)
ARG1=$(readlink -f "${1:?-}" 2>/dev/null || true)
if [ -n "$ARG1" ] && [ -f "$ARG1" ]; then
  CFG=$ARG1; CKPT=$(readlink -f "${2:?ckpt}"); TAG=${3:-$(basename "$ARG1" .yaml)}; GPU=${4:-0}
  EPISODE_DIR=""
else
  EPISODE=${1:?episode}; CKPT=$(readlink -f "${2:-checkpoints/mitty/Mitty_Model/epic_5B.ckpt}")
  TAG=${3:-$EPISODE}; GPU=${4:-0}
  EPISODE_DIR="$ROOT/outputs/mitty/rgb_only/${EPISODE}"
  CFG=""
fi
UPSTREAM_SHA="e41e3784f819e39e05616040bc635426bddb0581"
REPO="$ROOT/repositories/mitty"
PY="$ROOT/environments/mitty/bin/python"

RUN_ID="${TAG}_$(date +%Y%m%d_%H%M%S)"
LOGDIR="$ROOT/logs/mitty"
LOG="$LOGDIR/infer_${RUN_ID}.log"
VRAM="$LOGDIR/vram_${RUN_ID}.txt"
META="$LOGDIR/run_${RUN_ID}.json"
mkdir -p "$LOGDIR"
: > "$LOG"
: > "$VRAM"

# ---- render the config from the template (no machine paths in the repo) ----
if [ -z "${CFG:-}" ]; then
  mkdir -p "$EPISODE_DIR"
  CFG="$LOGDIR/config_${RUN_ID}.yaml"
  MODEL_DIR="$ROOT/checkpoints/mitty/base_wan22_ti2v_5b" \
  OUTPUT_ROOT="$ROOT/outputs/mitty/rgb_only" \
  VIDEO_DIR="$EPISODE_DIR" \
  EXP_NAME="$EPISODE" \
  envsubst < "$ROOT/configs/mitty/inference.tmpl.yaml" > "$CFG" || { echo "render failed" >&2; exit 3; }
  NV=$(ls "$EPISODE_DIR"/*.mp4 2>/dev/null | wc -l)
  if [ "$NV" -ne 1 ]; then
    echo "[run_infer][$RUN_ID] ERROR: episode dir must hold exactly 1 mp4, found $NV: $EPISODE_DIR" | tee -a "$LOG" >&2
    echo "  derived artefacts (compare_*, robot_only_*) belong in $EPISODE_DIR/viz/" | tee -a "$LOG" >&2
    exit 3
  fi
fi

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH="$REPO"
export HF_HUB_OFFLINE=1
# torch 2.6 defaults to weights_only=True and rejects the omegaconf DictConfig
# stored inside the official LoRA checkpoint.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

fail() { echo "[run_infer][$RUN_ID] ERROR: $*" | tee -a "$LOG" >&2; exit 3; }

# ---- preflight -----------------------------------------------------------
{
  echo "run_id=$RUN_ID"
  echo "tag=$TAG gpu=$GPU"
  echo "config=$CFG"
  echo "ckpt=$CKPT"
  echo "python=$PY ($($PY -V 2>&1))"
  echo "started=$(date -Iseconds)"
} >> "$LOG"

[ -d "$REPO" ] || fail "upstream repo missing: $REPO"
[ -f "$CFG" ] || fail "config missing: $CFG"
[ -f "$CKPT" ] || fail "checkpoint missing: $CKPT"
[ -x "$PY" ] || fail "python env missing: $PY"
grep -q '^model_id:' "$CFG" || fail "config has no model_id"
MODEL_DIR=$(sed -n 's/^model_id:[[:space:]]*"\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$CFG" | head -1)
[ -d "$MODEL_DIR" ] || fail "base model dir missing: $MODEL_DIR"
[ -f "$MODEL_DIR/model_index.json" ] || fail "base model incomplete (no model_index.json)"

HEAD_SHA=$( (cd "$REPO" && git rev-parse HEAD) 2>/dev/null )
[ "$HEAD_SHA" = "$UPSTREAM_SHA" ] || fail "upstream HEAD is $HEAD_SHA, expected $UPSTREAM_SHA"
if (cd "$REPO" && git diff --quiet -- src/wan2_inference_plus.py); then
  fail "patches/0101 (bf16) is NOT applied; refusing to run in fp32 (would OOM)"
fi
echo "upstream_sha=$HEAD_SHA" >> "$LOG"
(cd "$REPO" && git diff --stat) >> "$LOG" 2>&1

# ---- run, sampling memory for this run only -------------------------------
GPU_BASE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
echo "gpu_baseline_mib=$GPU_BASE" >> "$LOG"

cd "$REPO" || fail "cannot cd $REPO"
START_EPOCH=$(date +%s)
"$PY" src/wan2_inference_plus.py --config="$CFG" --seed=1234 --ckpt_path="$CKPT" >> "$LOG" 2>&1 &
PY_PID=$!

while kill -0 "$PY_PID" 2>/dev/null; do
  T=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null)
  P=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F',' -v p="$PY_PID" '($1+0)==(p+0) {print $2+0; exit}')
  echo "$(date +%s) ${T:-0} ${P:-0}" >> "$VRAM"
  sleep 1
done
wait "$PY_PID"; RC=$?
END_EPOCH=$(date +%s)

# ---- verify the artefact -------------------------------------------------
EXP_NAME=$(sed -n "s/^experiment_name:[[:space:]]*'\{0,1\}\([^']*\)'\{0,1\}\$/\1/p" "$CFG" | head -1)
OUTROOT=$(sed -n 's/^output_root:[[:space:]]*"\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$CFG" | head -1)
OUT_VID="$OUTROOT/$EXP_NAME/infer_samples/batch_0.mp4"
VERIFY="missing"
if [ -f "$OUT_VID" ]; then
  MTIME=$(stat -c %Y "$OUT_VID")
  if [ "$MTIME" -ge "$START_EPOCH" ]; then
    N=$("$PY" - "$OUT_VID" <<'PYEOF' 2>/dev/null
import sys, av
with av.open(sys.argv[1]) as c:
    print(sum(1 for _ in c.decode(c.streams.video[0])))
PYEOF
)
    if [ -n "${N:-}" ] && [ "$N" -ge 1 ]; then VERIFY="ok frames=$N"; else VERIFY="undecodable"; fi
  else
    VERIFY="stale (older than this run)"
  fi
fi

PEAK_TOTAL=$(awk '{if($2>m)m=$2} END{print m+0}' "$VRAM")
PEAK_PROC=$(awk '{if($3>m)m=$3} END{print m+0}' "$VRAM")
DENOISE=$(grep -oE "50/50 \[[0-9]{2}:[0-9]{2}<" "$LOG" | tail -1 | sed 's/.*\[//; s/<//')

cat > "$META" <<EOF
{
  "run_id": "$RUN_ID",
  "tag": "$TAG",
  "episode_config": "$(basename "$CFG")",
  "experiment_name": "$EXP_NAME",
  "ckpt": "$CKPT",
  "ckpt_bytes": $(stat -c %s "$CKPT"),
  "upstream_sha": "$HEAD_SHA",
  "gpu": $GPU,
  "gpu_baseline_mib": ${GPU_BASE:-0},
  "peak_gpu_total_mib": ${PEAK_TOTAL:-0},
  "peak_process_mib": ${PEAK_PROC:-0},
  "wall_seconds": $((END_EPOCH - START_EPOCH)),
  "denoise_time": "${DENOISE:-}",
  "output_video": "$OUT_VID",
  "verify": "$VERIFY",
  "exit_code": $RC,
  "finished": "$(date -Iseconds)"
}
EOF

echo "[run_infer][$RUN_ID] exit=$RC verify=$VERIFY peak_proc=${PEAK_PROC}MiB peak_card=${PEAK_TOTAL}MiB wall=$((END_EPOCH-START_EPOCH))s"
echo "[run_infer][$RUN_ID] meta=$META" >> "$LOG"
[ "$RC" -eq 0 ] || exit "$RC"
[ "$VERIFY" = "missing" ] && exit 4
case "$VERIFY" in ok*) exit 0 ;; *) exit 5 ;; esac
