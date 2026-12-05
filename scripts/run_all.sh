#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 一键复现本阶段全部数据准备工作（可重复执行，结果幂等）
#
#   ssh lijh@222.29.51.96
#   cd /scratch2/lijh/Human2Robot
#   bash scripts/run_all.sh
#
# 步骤:
#   0. 环境检查（只读）                     -> logs/env_check.log
#   1. 创建独立 venv（若不存在）             -> .venv/
#   2. 记录官方 repo 列表 + LFS sha256       -> metadata/remote_filelist.json
#   3. 下载数据集（断点续传）                -> datasets/LIBERO-Ego/raw/
#   4. 完整性 + 结构检查，生成索引           -> metadata/*
#   5. 生成 20 条 smoke-test 子集 + 预览图   -> samples/, metadata/smoke_test_20.jsonl
# ---------------------------------------------------------------------------
set -euo pipefail
ROOT="${ROOT:-/scratch2/lijh/Human2Robot}"
cd "$ROOT"
mkdir -p logs datasets/LIBERO-Ego/{raw,metadata,samples}

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

echo "== 0. environment check =="
bash scripts/check_env.sh

if [ ! -x "$ROOT/.venv/bin/python" ]; then
  echo "== 1. create isolated venv =="
  # 任选一个已有的 python3 (>=3.9) 作为解释器；不修改该环境，只借用解释器建 venv
  BASE_PY="${BASE_PY:-/scratch/lijh/.conda/envs/rlds_env/bin/python3.9}"
  "$BASE_PY" -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/pip" install -q -U pip setuptools wheel -i https://pypi.tuna.tsinghua.edu.cn/simple
  "$ROOT/.venv/bin/pip" install --only-binary=:all: \
      "huggingface_hub[cli]" hf_transfer -i https://pypi.tuna.tsinghua.edu.cn/simple
  "$ROOT/.venv/bin/pip" install --only-binary=:all: \
      "av>=10,<13" numpy h5py pillow pandas tqdm imageio-ffmpeg -i https://pypi.tuna.tsinghua.edu.cn/simple
else
  echo "== 1. venv already present, skip =="
fi

echo "== 2. official file list + LFS sha256 =="
.venv/bin/python scripts/fetch_remote_filelist.py

echo "== 3. download =="
bash scripts/download_libero_ego.sh

echo "== 4. inspect + index =="
.venv/bin/python scripts/inspect_libero_ego.py --workers 20

echo "== 5. smoke test subset =="
.venv/bin/python scripts/make_smoke_subset.py --workers 20

echo "== done =="
du -sh datasets/LIBERO-Ego/raw
wc -l datasets/LIBERO-Ego/metadata/manifest.jsonl datasets/LIBERO-Ego/metadata/smoke_test_20.jsonl
