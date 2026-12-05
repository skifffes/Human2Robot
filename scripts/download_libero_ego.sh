#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# LIBERO-Ego 数据集下载脚本（Hugging Face Hub）
#
# 特性:
#   * 断点续传 / 可重复执行（hf download 会跳过已完整下载的文件）
#   * 记录 repo id / revision / commit SHA / 下载命令到日志
#   * 使用 hf-mirror.com 镜像（服务器直连 huggingface.co 不通）
#   * 不修改、不重新编码任何原始视频
#
# 用法:
#   bash scripts/download_libero_ego.sh
# 环境变量:
#   ROOT            项目根目录，默认 /scratch2/lijh/Human2Robot
#   REVISION        可选，指定 commit SHA 或分支，默认下载 main 并记录实际 SHA
#   HF_ENDPOINT     默认 https://hf-mirror.com
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="${ROOT:-/scratch2/lijh/Human2Robot}"
REPO_ID="LIBERO-Ego/LIBERO-Ego"
REPO_TYPE="dataset"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

TARGET="$ROOT/datasets/LIBERO-Ego/raw"
LOG_DIR="$ROOT/logs"
mkdir -p "$TARGET" "$LOG_DIR"
LOG="$LOG_DIR/download_$(date +%Y%m%d_%H%M%S).log"

HF="$ROOT/.venv/bin/hf"
PY="$ROOT/.venv/bin/python"

{
  echo "=============================================================="
  echo "start_at        : $(date -Is)"
  echo "repo_id         : $REPO_ID"
  echo "repo_type       : $REPO_TYPE"
  echo "hf_endpoint     : $HF_ENDPOINT"
  echo "target_dir      : $TARGET"
  echo "hf_hub_version  : $($PY -c 'import huggingface_hub as h;print(h.__version__)')"
  echo "host            : $(hostname)"
  echo "=============================================================="
} | tee "$LOG"

# 解析 revision -> 实际 commit SHA（记录数据版本）
SHA="$("$PY" - "$REPO_ID" <<'PYEOF'
import sys
from huggingface_hub import HfApi
api = HfApi()
info = api.dataset_info(sys.argv[1])
print(info.sha)
PYEOF
)"
echo "resolved_commit_sha : $SHA" | tee -a "$LOG"

# 记录文件清单（官方 siblings，含大小），用于后续完整性核对
"$PY" - "$REPO_ID" "$ROOT/datasets/LIBERO-Ego/metadata" "$SHA" <<'PYEOF' | tee -a "$LOG"
import json, sys
from huggingface_hub import HfApi
repo_id, meta_dir, sha = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
info = api.dataset_info(repo_id, revision=sha, files_metadata=True)
files = []
total = 0
for s in info.siblings:
    size = getattr(s, "size", None) or 0
    total += size
    files.append({"path": s.rfilename, "size": size})
out = {
    "repo_id": repo_id,
    "repo_type": "dataset",
    "commit_sha": sha,
    "last_modified": str(info.lastModified),
    "license": (info.cardData or {}).get("license"),
    "num_files": len(files),
    "total_bytes": total,
    "files": sorted(files, key=lambda x: x["path"]),
}
with open(f"{meta_dir}/remote_filelist.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"remote_filelist   : {len(files)} files, {total/1e9:.3f} GB -> {meta_dir}/remote_filelist.json")
PYEOF

echo "---- hf download begin ----" | tee -a "$LOG"
set +e
if [ -n "${REVISION:-}" ]; then
  "$HF" download "$REPO_ID" --repo-type "$REPO_TYPE" --revision "$REVISION" \
      --local-dir "$TARGET" --max-workers "${HF_MAX_WORKERS:-8}" 2>&1 | tee -a "$LOG"
else
  "$HF" download "$REPO_ID" --repo-type "$REPO_TYPE" --revision "$SHA" \
      --local-dir "$TARGET" --max-workers "${HF_MAX_WORKERS:-8}" 2>&1 | tee -a "$LOG"
fi
RC=${PIPESTATUS[0]}
set -e
echo "---- hf download end (rc=$RC) ----" | tee -a "$LOG"

echo "finish_at       : $(date -Is)" | tee -a "$LOG"
echo "du -sh target   : $(du -sh "$TARGET" | cut -f1)" | tee -a "$LOG"
exit $RC
