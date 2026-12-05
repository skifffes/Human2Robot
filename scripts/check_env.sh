#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 记录目标服务器环境信息（只读，不修改任何系统配置）
#   bash scripts/check_env.sh
# 输出: logs/env_check.log
# ---------------------------------------------------------------------------
set -uo pipefail
ROOT="${ROOT:-/scratch2/lijh/Human2Robot}"
mkdir -p "$ROOT/logs"
OUT="$ROOT/logs/env_check.log"
{
echo "############ LIBERO-Ego environment check ############"
echo "timestamp : $(date -Is)"
echo
echo "===== 1. OS / user ====="
uname -a
head -5 /etc/os-release 2>/dev/null
echo "user      : $(id -un)  uid=$(id -u)  groups=$(id -Gn)"
echo "home      : $HOME"
echo "cpu model : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
echo "cpu cores : $(nproc) threads / $(grep -c ^processor /proc/cpuinfo) logical"
echo
echo "===== 2. GPU ====="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,pstate --format=csv
else
  echo "nvidia-smi: MISSING"
fi
echo
echo "===== 3. Memory / swap ====="
free -h
echo
echo "===== 4. Disk / mounts ====="
df -hT | grep -vE 'tmpfs|devtmpfs|overlay'
echo
echo "--- writability of candidate roots ---"
for d in "$HOME" /scratch2 /scratch2/lijh /tmp /scratch; do
  if [ -w "$d" ]; then echo "writable     : $d"; else echo "not-writable : $d"; fi
done
echo
echo "===== 5. Toolchain ====="
for t in python3 python2 python conda mamba git ffmpeg ffprobe hf huggingface-cli aria2c tmux screen rsync curl wget unzip tar; do
  p="$(command -v "$t" 2>/dev/null)"
  printf '%-16s %s\n' "$t" "${p:-MISSING}"
done
echo
echo "--- python versions ---"
/usr/bin/python --version 2>&1 | sed 's/^/system python   : /'
if [ -x "$ROOT/.venv/bin/python" ]; then
  "$ROOT/.venv/bin/python" -V 2>&1 | sed 's/^/project venv    : /'
  "$ROOT/.venv/bin/python" -c "import huggingface_hub as h; print('huggingface_hub :', h.__version__)" 2>&1
  "$ROOT/.venv/bin/python" -c "import h5py; print('h5py            :', h5py.__version__)" 2>&1
  "$ROOT/.venv/bin/python" -c "import av; print('PyAV            :', av.__version__)" 2>&1
  "$ROOT/.venv/bin/python" -c "import numpy; print('numpy           :', numpy.__version__)" 2>&1
  "$ROOT/.venv/bin/python" -c "import imageio_ffmpeg as f; print('ffmpeg (bundled):', f.get_ffmpeg_exe())" 2>&1
  FF="$("$ROOT/.venv/bin/python" -c 'import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())' 2>/dev/null)"
  if [ -n "${FF:-}" ] && [ -x "$FF" ]; then
    "$FF" -version 2>&1 | head -2
  fi
fi
echo
echo "===== 6. Network reachability (HF) ====="
for u in https://huggingface.co https://hf-mirror.com https://cdn-lfs.hf-mirror.com https://pypi.org/simple/ https://pypi.tuna.tsinghua.edu.cn/simple/ https://github.com https://api.github.com; do
  printf '%-45s ' "$u"
  curl -s -o /dev/null -m 15 -w 'http=%{http_code} time=%{time_total}s\n' "$u" || echo "FAILED"
done
echo
echo "===== 7. Relevant env vars ====="
env | grep -iE 'HF_|HUGGING|HTTP_PROXY|HTTPS_PROXY|NO_PROXY|CUDA|CONDA' | sed 's/=.*TOKEN.*/=<hidden>/' || true
echo
echo "===== 8. Existing LIBERO-Ego copies ====="
if [ -d "$ROOT/datasets/LIBERO-Ego/raw" ]; then
  echo "found: $ROOT/datasets/LIBERO-Ego/raw  ($(du -sh "$ROOT/datasets/LIBERO-Ego/raw" | cut -f1))"
else
  echo "not found under $ROOT"
fi
find "$HOME" /scratch2/lijh -maxdepth 4 -iname '*libero*' 2>/dev/null | head -20
echo
echo "===== 9. Disk usage of project ====="
du -sh "$ROOT"/* 2>/dev/null
} | tee "$OUT"
echo "written: $OUT"
