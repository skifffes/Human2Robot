# datasets/

数据集原始文件体积较大，**不进入 git**，只保留在本机 / 服务器的磁盘上。

| 位置 | 内容 |
|---|---|
| 服务器（权威副本） | `/scratch2/lijh/Human2Robot/datasets/LIBERO-Ego/` |
| 版本 | `LIBERO-Ego/LIBERO-Ego` @ `6d57cc2fb0beff039e8ff7c439d4b8fadcba8c60` |
| 体积 | 2.107 GB / 4044 文件 / 2000 episodes |

重新获取（服务器上执行）：

```bash
cd /scratch2/lijh/Human2Robot
bash scripts/download_libero_ego.sh     # 断点续传
.venv/bin/python scripts/fetch_remote_filelist.py
.venv/bin/python scripts/inspect_libero_ego.py
```

仓库内只提交 `metadata/`（索引与统计）、`samples/previews/`（20 张预览图）以及 `scripts/`。
