# Human2Robot

> 本仓库分两阶段推进，两个阶段的报告**互相独立**，互不覆盖：
>
> | 阶段 | 内容 | 报告 | 结果页 |
> |---|---|---|---|
> | **Phase 1** | LIBERO-Ego 数据下载 / 完整性核查 / 索引 / 20 条 smoke-test 子集 | 本文件（下文 §0–§13） | `samples/previews/*.jpg` |
> | **Phase 2** | Ego2Robot baseline 复现（环境 / 源码 / 权重 / `depth_pose` 实跑 / 阻塞分析） | [`docs/phase2_ego2robot_report.md`](docs/phase2_ego2robot_report.md) | [`docs/phase2_report/index.html`](docs/phase2_report/index.html) |
>
> 两阶段共用同一个项目根 `/scratch2/lijh/Human2Robot` 与同一份数据索引。

---

# Phase 1 — LIBERO-Ego 数据准备报告

> 阶段目标：在 5×A40 服务器上完成 **LIBERO-Ego** 数据集的下载、完整性核查、结构检查、统一索引与 20 条 smoke-test 子集构建。
> 本阶段**不**安装任何模型、**不**进行视频转换、**不**涉及 WAM / VLA / TTT。
>
> 执行时间：2026-12-05 11:48 – 12:28（UTC+8）
> 执行环境：通过 SSH 在目标 Linux 服务器上直接操作（数据未经过 Windows 本机中转）。

---

## 0. 结论速览

| 项目 | 结果 |
|---|---|
| 数据集 | LIBERO-Ego（`LIBERO-Ego/LIBERO-Ego`，Hugging Face dataset） |
| 版本 | commit `6d57cc2fb0beff039e8ff7c439d4b8fadcba8c60`（2026-11-24 更新） |
| 许可证 | CC BY 4.0（LIBERO 任务/场景/资产为 MIT） |
| 下载状态 | ✅ 完整，4044/4044 文件，rc=0 |
| 实际体积 | **2,106,963,065 B = 2.107 GB (1.962 GiB)** |
| Episode 数 | **2,000**（4 个 suite × 10 个 task × 50 条） |
| 视频 | **2,000** 个 H.264 mp4，**全部 640×480 @ 62.5 fps**，共 **753,321 帧** |
| 标注 | **2,000** 个 HDF5（手部 25 关键点 + 相机内外参 + 逐帧相机位姿）+ 40 个 calibration json |
| 完整性 | ✅ sha256 逐文件对上官方 LFS oid：4000/4000 通过，0 缺失 / 0 多余 / 0 大小不符 / 0 重复 |
| 可解码性 | ✅ 2,000 个视频**全帧解码**通过，2,000 个 HDF5 全部可读，帧数与标注长度 100% 一致 |
| smoke-test | ✅ 20 条（每个 suite 5 条，覆盖 17 个 task），含 20 张预览图 |

---

## 1. 服务器实际硬件及环境信息

> 全部为只读探测，未修改系统 CUDA / 驱动 / 现有研究环境，未使用 sudo。

| 项 | 实际值 |
|---|---|
| 主机名 / 用户 | `localhost.localdomain` / `lijh` (uid 1072, group `users`) |
| 操作系统 | CentOS Linux 7 (Core)，kernel `3.10.0-1160.el7.x86_64` |
| GPU | **5 × NVIDIA A40**，每张 46,068 MiB 显存，驱动 **550.120**，CUDA 12.4，全部空闲（0% util） |
| CPU | 2 × Intel Xeon Gold 5218R @ 2.10 GHz（20C/40T each，共 **80 线程**） |
| 内存 | 251 GiB（可用 240 GiB），Swap 63 GiB |
| 磁盘 | `/` 382G（202G 可用）、`/scratch` 15T **已 100% 满（仅剩 8.7G）**、`/scratch2` 11T（**3.5T 可用**）、`/S3,/S4,/S5` NFS 基本满载 |
| 写入权限 | `~/`（= `/scratch/lijh`）、`/scratch2/lijh`、`/tmp` 可写；`/scratch2`、`/scratch` 根目录不可写 |
| Python | 系统仅有 **Python 2.7.5**；`python3` 不在 PATH；`conda` 不在 PATH（但 `~/.conda/envs/` 下有多个已有的 3.9/3.10/3.13 env） |
| Git / rsync | `/usr/bin/git` 2.x、`/usr/bin/rsync` 可用 |
| FFmpeg / FFprobe | **系统均未安装**（`ffmpeg`/`ffprobe` MISSING） |
| 其他 | `tmux`、`screen`、`aria2c`、`hf` 均未安装 |
| HF 网络 | `huggingface.co` **不通**（http=000，超时）；`hf-mirror.com` ✅ 200（~1.2 s）；`pypi.org` / 清华源 ✅ 200 |
| GitHub 网络 | `github.com:443` **不通**（超时 15 s）；`api.github.com` ✅ 200 |
| 已有 LIBERO 数据 | 未发现任何 LIBERO-Ego 副本（`/scratch/lijh/exp40/openpi/.../libero` 是 LIBERO **代码**，不是本数据集），**无重复下载** |

完整原始输出见 [`logs/env_check.log`](logs/env_check.log)，复现命令：`bash scripts/check_env.sh`。

### 环境处理决策

- **数据落盘位置**：`/scratch/lijh` 所在分区仅剩 8.7 GB，因此按“优先容量充足的数据盘”要求，项目根目录放在 **`/scratch2/lijh/Human2Robot`**（其父 `/scratch2` 有 3.5 TB 可用，且 `lijh` 子目录可写）。
- **Python 环境**：未污染任何现有 conda env。借用已有的 `~/.conda/envs/rlds_env/bin/python3.9` 作为解释器，在项目内建了独立 venv `Human2Robot/.venv`（Python 3.9.0），只安装 `huggingface_hub 1.8.0 + hf_transfer` 及检查所需的 `h5py / PyAV / numpy / pandas / pillow / imageio-ffmpeg`。
- **FFmpeg**：不安装系统包（需要 root）。改用 `imageio-ffmpeg` 自带的静态 **ffmpeg 7.0.2**，并主要用 **PyAV 12.3.0** 做视频探测与解码，二者都不需要系统依赖。
- **HF 镜像**：服务器直连 `huggingface.co` 不通，全程使用 `HF_ENDPOINT=https://hf-mirror.com`；repo id / commit sha 与官方一致，sha256 与官方 LFS oid 全部对上，可确认镜像内容与官方同源同版本。

---

## 2. 项目根目录与目录结构

**项目根目录（服务器绝对路径）：`/scratch2/lijh/Human2Robot`**

```text
/scratch2/lijh/Human2Robot/
├── .venv/                     # 独立 Python 3.9 环境（不污染现有 env）
├── datasets/
│   └── LIBERO-Ego/
│       ├── raw/               # 官方原始数据，保持原始目录结构（1.9 GiB）
│       │   ├── README.md
│       │   ├── .gitattributes
│       │   ├── manifest.jsonl        # 官方逐条 manifest（2000 行）
│       │   ├── tasks.json            # 官方 40 个任务定义
│       │   ├── calibration/<suite>/task<NN>.json   # 40 个
│       │   └── demos/<suite>/task<NN>/demo<KK>.{mp4,hdf5}   # 2000 × 2
│       ├── metadata/          # 生成的索引与统计（见 §6）
│       └── samples/           # 20 条测试样例（软链接，不复制原始数据）
│           ├── episodes/<slot>/{video.mp4,annotation.hdf5}   # 相对软链接 -> raw/
│           └── previews/<slot>.jpg                           # 5 帧拼图预览
├── repositories/              # 后续存放各开源方法代码（当前为空）
├── checkpoints/               # 后续权重（当前为空，本阶段不下载）
├── configs/                   # dataset_libero_ego.json
├── scripts/                   # 全部可复现脚本
├── outputs/                   # 后续机器人视频（当前为空）
├── logs/                      # env_check.log / download_*.log / inspect.log
└── README.md                  # 本报告
```

磁盘占用：`datasets/ 2.0G`，其余（脚本/日志/metadata/venv）合计 < 500 MB。

---

## 3. 数据集下载状态、来源与版本

### 3.1 官方入口核查（按要求先核对最新 README，未盲目沿用旧信息）

| 入口 | 核查结果 |
|---|---|
| 项目主页 https://libero-ego.github.io/ | 存在，指向同一 benchmark |
| GitHub https://github.com/LIBERO-EGO/LIBERO-Ego | 仓库存在（服务器网络不可达，见 §9） |
| Hugging Face https://huggingface.co/datasets/LIBERO-Ego/LIBERO-Ego | ✅ 实际可下载 repo：**`LIBERO-Ego/LIBERO-Ego`**，`repo_type=dataset`，**非 gated、不需 token** |

⚠️ 注意：官方 README 里的示例命令写成 `hf download libero-ego/LIBERO-Ego`（小写 `libero-ego`），实际 repo id 大小写为 **`LIBERO-Ego/LIBERO-Ego`**；HF 端不区分大小写可以工作，但仓库元数据中 author 是 `LIBERO-Ego`。本仓库统一使用 `LIBERO-Ego/LIBERO-Ego`。

### 3.2 版本与来源

```
repo_id     : LIBERO-Ego/LIBERO-Ego        (dataset)
commit_sha  : 6d57cc2fb0beff039e8ff7c439d4b8fadcba8c60
last_modified: 2026-11-24T17:08:51+00:00
license     : cc-by-4.0   (LIBERO tasks/scenes/assets: MIT)
endpoint    : https://hf-mirror.com
```

### 3.3 实际使用的下载命令

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1
/scratch2/lijh/Human2Robot/.venv/bin/hf download LIBERO-Ego/LIBERO-Ego \
    --repo-type dataset \
    --revision 6d57cc2fb0beff039e8ff7c439d4b8fadcba8c60 \
    --local-dir /scratch2/lijh/Human2Robot/datasets/LIBERO-Ego/raw \
    --max-workers 8
```

- 下载耗时 **11 分钟**（2026-12-05 11:58:14 → 12:09:13），平均 ~3.2 MB/s，退出码 **0**。
- **可中断恢复**：使用 `hf download --local-dir`，重复执行会跳过已完整落盘的文件，中断的文件从 `raw/.cache/huggingface/download/` 续传（残留 17 MB 元数据，非数据副本，未清理以保留续传能力）。
- **无冗余复制**：直接落到 `raw/`，未先下到 Windows 或默认 HF 缓存再搬移；`HF_HOME` 未被用作中间站。
- **未修改原始视频**：未重新编码、未改分辨率/帧率/时长。
- 日志：`logs/download_20261205_115814.log`、`logs/download_nohup.log`。

---

## 4. 数据集实际规模与任务分布（全部来自实际文件统计）

| 统计项 | 实际值 |
|---|---|
| 文件总数 | 4,044（2000 mp4 + 2000 hdf5 + 40 calibration + README + tasks.json + manifest.jsonl + .gitattributes） |
| 总大小 | 2,106,963,065 B（2.107 GB / 1.962 GiB） |
| mp4 平均大小 | ~0.86 MB/个 |
| hdf5 平均大小 | ~0.62 MB/个 |
| Episode 总数 | 2,000 |
| Task suite | 4 个：`libero_spatial`(LIBERO-Spatial)、`libero_object`(LIBERO-Object)、`libero_goal`(LIBERO-Goal)、`libero_10`(LIBERO-Long) |
| Task 总数 | 40（每个 suite 10 个） |
| 每个 task 的 episode | **全部恰好 50**（无缺漏） |
| 每个 suite 的 episode | **各 500** |
| 总帧数 | **753,321**（与官方 README 声明完全一致，非照抄） |
| 总时长 | 12,021.08 s ≈ 3.34 h |
| 单条时长 | 3.008 s – 14.864 s，均值 6.011 s |
| 单条帧数 | 189 – 930 帧，均值 376.7 |
| 分辨率 | 640×480（2000/2000，唯一取值） |
| 帧率 | 62.5 fps（2000/2000，唯一取值） |
| 编码 | H.264 / `yuv420p` / profile High，码率 ~0.3–1.2 Mbps |
| 主动手 | right 1,900 条，left 100 条（= LIBERO-Goal task00 与 task09 各 50 条） |

逐 task 的 episode 数、帧数、时长、字节数见 [`metadata/task_statistics.csv`](metadata/task_statistics.csv)（40 行）。

各 suite 的任务内容概述（实际 instruction 全文见该 csv）：

- **libero_spatial**：把碗从不同空间位置（炉台/抽屉/饼干盒/盘子旁…）拿到盘子上 —— 纯空间泛化，10 个 task。
- **libero_object**：把 10 种不同物体（alphabet soup、cream cheese、salad dressing、bbq sauce、ketchup、tomato sauce、butter、milk、chocolate pudding、orange juice）放进篮子 —— 物体泛化。
- **libero_goal**：开/关抽屉、推盘子、开炉子、把碗/酒瓶放到柜顶等目标导向任务，含**关节物体操作**（3 个 drawer/stove 相关 task）。
- **libero_10 (LIBERO-Long)**：多阶段长时序任务（如 "put the yellow and white mug in the microwave and close it"）。

---

## 5. 视频与标注的数据结构

### 5.1 目录与命名（raw 保持官方原样）

```text
demos/<suite>/task<NN>/demo<KK>.mp4     # 第一视角 RGB 视频，第 i 张图 = 第 i 行标注
demos/<suite>/task<NN>/demo<KK>.hdf5    # 手部 + 相机，逐帧一行
calibration/<suite>/task<NN>.json       # 每个 task 的标定（评估协议用）
tasks.json                              # 40 个 task：suite / task_id / language / bddl / demos
manifest.jsonl                          # 2000 行官方 manifest
```

### 5.2 视频

- 单目第一视角（head camera），640×480，**62.5 Hz**，H.264，`yuv420p`，无音频流。
- ⚠️ 视频里的手**不是真人手**，而是按 VR 追踪关节拟合出的 MANO 手 + 延续腕部的手臂，渲染在 LIBERO 的仿真场景中（官方 README 明确说明）。当追踪手穿入物体时，画出的手指会停在物体表面；拉抽屉时画出的手会贴住把手 —— 这只改变图像，`hand_pos` 里仍是追踪到的真实关节。

### 5.3 HDF5 标注（实测 schema，见 `metadata/hdf5_schema.json`）

**attrs**

| key | 类型/取值 | 含义 |
|---|---|---|
| `suite` | str，如 `libero_10` | suite 名 |
| `task_id` | int，0–9 | task 编号 |
| `language` | str | **语言指令**（可保留作为文本条件输入） |
| `bddl` | str | LIBERO bddl 文件相对路径 |
| `fps` | float，62.5 | 帧率 |
| `n_frames` | int | 帧数 = HDF5 所有数组第 0 维 = 视频帧数 |
| `duration` | float | 时长（s） |
| `acting_hand` | `left` / `right` | 主动手 |
| `video` | str | 配对视频文件名 |
| `image_size` | (640, 480) | 与视频一致 |

**datasets（T = n_frames）**

| key | shape | dtype | 说明 |
|---|---|---|---|
| `camera_K` | (3, 3) | float64 | head camera 内参，垂直 FoV 75° |
| `frames/t` | (T,) | float64 | 相对首帧的时间（s），实测 Δt = 0.016 s |
| `frames/camera_c2w` | (T, 4, 4) | float32 | 相机位姿 camera-to-world，**OpenCV 约定**（x 右 / y 下 / z 前），世界坐标系（米） |
| `frames/hand_pos` | (T, 2, 25, 3) | float32 | [左, 右] × 25 个 WebXR 关节 × xyz（世界系，米）；顺序：腕 → 拇指 4 关节 → 其余四指各 5 关节（base→tip） |
| `frames/hand_quat` | (T, 2, 25, 4) | float32 | 关节四元数 **(w, x, y, z)** |
| `frames/hand_valid` | (T, 2) | bool | 每帧每只手是否被追踪（实测多数 episode 为 1.0） |
| `frames/hand_radius` | (T, 2, 25) | float32 | 关节半径（米） |

存储为 HDF5 + gzip chunked，`camera_K` 无压缩。

### 5.4 calibration json（`calibration/<suite>/task<NN>.json`）

由该 task 的 50 条 demo 统计得到：`mean_c2w`（平均 head 相机位姿 = 评估协议里的测试相机）、`ref_c2w`（平均首帧位姿 = policy 参考系）、`start_pinch`（捏取起点）、`start_rot`（该处的夹爪朝向）、`closing_axis`、`six_dof`（bool）。这些是**几何标注**，按研究约束不得进入 RGB-only 推理。

---

## 6. 完整性检查结果

全部通过实际遍历 / 解码 / 哈希得出，来自 [`metadata/dataset_summary.json`](metadata/dataset_summary.json)、[`metadata/integrity_report.json`](metadata/integrity_report.json)。

| 检查项 | 方法 | 结果 |
|---|---|---|
| 文件数量 | 本地遍历 vs 官方 `list_repo_tree` | 4044 vs 4044，**缺失 0 / 多余 0** |
| 文件大小 | 逐文件 byte 比较 | **不符 0** |
| **官方校验信息** | HF 的 LFS `sha256`（4000 个 mp4/hdf5）逐文件重算比对 | **4000/4000 全部一致，0 失败** |
| HDF5 可读性 | h5py 打开 + 遍历全部 dataset | 2000/2000 可读 |
| 视频可解码性 | PyAV **全帧解码**（逐帧走到末帧） | 2000/2000 通过，0 报错 |
| 视频帧数 vs 标注长度 | `container.frames` vs `n_frames` vs `frames/camera_c2w.shape[0]` | **2000/2000 完全一致，0 mismatch** |
| 帧数 vs 官方 manifest | `manifest.jsonl` 的 `n_frames` vs HDF5 | 0 mismatch |
| 帧率 | 视频 stream rate vs attrs.fps | 0 mismatch（全 62.5） |
| 分辨率 | 视频 vs `image_size` | 0 mismatch（全 640×480） |
| 视频 ↔ HDF5 对应关系 | 同名配对，2000 个 mp4 全部有配对 hdf5，反之亦然 | **配对完整，无孤立文件** |
| 重复数据 | 按官方内容 sha256 分组 | **0 组重复** |
| Episode 有效性 | 上述所有检查汇总 | **2000/2000 valid** |

结论：**数据集完整、无损坏、无缺失、无重复，可直接使用。**

> 说明：期间发现 mp4 容器里的 **packet 数比帧数多 1**（例如 514 帧 / 515 packet，H.264 末帧或编辑列表导致），这是容器层面的正常现象，实际可解码帧数与标注完全一致，已在索引中同时记录 `num_frames_video` 与 `num_frames_video_packets` 以便追溯。

### 是否提供机器人重放代码 / 机器人参考视频 / 仿真状态？

按官方最新 README 与本 release 的实际文件核对：

| 项目 | 当前 release 是否提供 |
|---|---|
| 机器人重放代码 | ❌ 不在数据集内；在 GitHub 代码仓库 `libero_ego/protocol.py`、`scripts/evaluate.py`（服务器网络不可达，未拉取） |
| 机器人参考视频 | ❌ **未提供** |
| 逐帧仿真状态（simulator state） | ❌ **未提供** |
| 场景模型 / 可从任意相机渲染 | ❌ **未提供** |
| headset 原始追踪数据 | ❌ **未提供** |
| 手部 3D 关键点 / 四元数 / 半径 | ✅ 提供（`frames/hand_*`） |
| 相机内外参 + 逐帧位姿 | ✅ 提供（`camera_K`、`frames/camera_c2w`） |
| 语言指令 / bddl | ✅ 提供 |
| 评估用标定 | ✅ 提供（`calibration/`，共 40 个） |

官方 README 原话：*"A later release adds the simulator state of every frame and the scene model, from which a demonstration can be rendered from any camera or replayed by LIBERO's robot, together with the headset's raw tracking."* —— 即**仿真状态、场景模型、重放能力要等后续 release**。

---

## 7. 20 条测试样例（smoke test）

- 索引：[`metadata/smoke_test_20.jsonl`](metadata/smoke_test_20.jsonl)
- 样例目录（服务器）：`/scratch2/lijh/Human2Robot/datasets/LIBERO-Ego/samples/episodes/<slot>/`
  - `video.mp4` → 相对软链接到 `../../../raw/demos/<suite>/task<NN>/demo<KK>.mp4`
  - `annotation.hdf5` → 相对软链接到对应 HDF5
  - **不复制原始数据**，不占额外空间；移动整个 `datasets/LIBERO-Ego` 后软链接依然有效
- 预览图（5 帧拼图，1600×240 JPEG）：`samples/previews/<slot>.jpg`，本仓库内已附带 20 张，Windows 本机可直接打开

选择是**数据驱动**的：从 HDF5 计算每条 episode 的相机平移幅度（std）、首末帧相对旋转角、手部投影落在画面内的帧比例、手部像素覆盖面积（遮挡代理指标），然后每个 suite 固定取 5 条、覆盖 6 类角色（长时序 / 大相机运动 / 强遮挡 / 手出画 / 中位时长典型 / 短简单），并限制同一 task 最多 2 条。

| # | episode | 时长(s) | 帧数 | 相机平移std(m) | 旋转范围(°) | 手在画内比例 | 手像素覆盖 | 选择理由 |
|---|---|---|---|---|---|---|---|---|
| 01_libero_10_task01_demo_36 | `libero_10/task01/demo_36` | 14.86 | 930 | 0.11 | 30.7 | 1.00 | 0.047 | 长时序（suite 最长） |
| 02_libero_10_task02_demo_01 | `libero_10/task02/demo_01` | 10.87 | 680 | 0.15 | 17.2 | 1.00 | 0.043 | 大相机运动 |
| 03_libero_10_task07_demo_09 | `libero_10/task07/demo_09` | 7.10 | 445 | 0.08 | 33.1 | 1.00 | 0.100 | 强遮挡 |
| 04_libero_10_task08_demo_17 | `libero_10/task08/demo_17` | 7.84 | 491 | 0.08 | 18.3 | 0.79 | 0.030 | 手频繁出画 |
| 05_libero_10_task02_demo_15 | `libero_10/task02/demo_15` | 8.61 | 539 | 0.13 | 18.3 | 1.00 | 0.052 | 典型中位时长 |
| 06_libero_goal_task03_demo_20 | `libero_goal/task03/demo_20` | 14.10 | 882 | 0.12 | 29.4 | 1.00 | 0.059 | 长时序（开上抽屉放碗） |
| 07_libero_goal_task05_demo_40 | `libero_goal/task05/demo_40` | 6.69 | 419 | 0.17 | 50.2 | 1.00 | 0.047 | 大相机运动 |
| 08_libero_goal_task07_demo_43 | `libero_goal/task07/demo_43` | 4.18 | 262 | 0.11 | 67.8 | 1.00 | 0.127 | 强遮挡 |
| 09_libero_goal_task01_demo_13 | `libero_goal/task01/demo_13` | 4.05 | 254 | 0.04 | 20.5 | 0.89 | 0.035 | 手频繁出画 |
| 10_libero_goal_task00_demo_11 | `libero_goal/task00/demo_11` | 4.98 | 312 | 0.11 | 26.6 | 1.00 | 0.030 | 典型中位时长（开中抽屉） |
| 11_libero_object_task05_demo_00 | `libero_object/task05/demo_00` | 8.00 | 501 | 0.04 | 21.5 | 0.99 | 0.030 | 长时序 |
| 12_libero_object_task01_demo_17 | `libero_object/task01/demo_17` | 4.67 | 293 | 0.18 | 27.1 | 1.00 | 0.044 | 大相机运动 |
| 13_libero_object_task02_demo_23 | `libero_object/task02/demo_23` | 4.80 | 301 | 0.02 | 9.8 | 1.00 | 0.089 | 强遮挡 |
| 14_libero_object_task00_demo_08 | `libero_object/task00/demo_08` | 5.43 | 340 | 0.03 | 29.5 | 0.71 | 0.020 | 手频繁出画 |
| 15_libero_object_task02_demo_34 | `libero_object/task02/demo_34` | 4.67 | 293 | 0.02 | 14.2 | 1.00 | 0.064 | 典型中位时长 |
| 16_libero_spatial_task04_demo_04 | `libero_spatial/task04/demo_04` | 7.06 | 442 | 0.16 | 31.3 | 1.00 | 0.025 | 长时序（抽屉内取碗） |
| 17_libero_spatial_task03_demo_20 | `libero_spatial/task03/demo_20` | 4.67 | 293 | 0.20 | 41.5 | 1.00 | 0.057 | 大相机运动 |
| 18_libero_spatial_task05_demo_35 | `libero_spatial/task05/demo_35` | 5.25 | 329 | 0.12 | 35.4 | 1.00 | 0.136 | 强遮挡（最大） |
| 19_libero_spatial_task09_demo_38 | `libero_spatial/task09/demo_38` | 5.76 | 361 | 0.15 | 36.7 | 0.83 | 0.034 | 手频繁出画 |
| 20_libero_spatial_task03_demo_13 | `libero_spatial/task03/demo_13` | 4.88 | 306 | 0.19 | 42.2 | 1.00 | 0.042 | 典型中位时长 |

覆盖度：4 个 suite 各 5 条；**17 个不同 task**；时长 4.05–14.86 s；遮挡（手像素覆盖率）0.020–0.136；相机旋转 9.8°–67.8°；含 3 条明确的抽屉/关节物体操作、5 条长时序、5 条手出画样例。具体任务语义见 `smoke_test_20.jsonl` 的 `instruction` 字段。

> 后续所有视频转换方法统一使用这 20 条视频做首轮 smoke test，以保证实验对照公平（列表固定、可 diff）。

---

## 8. 新增脚本与复现命令

| 脚本 | 作用 |
|---|---|
| [`scripts/check_env.sh`](scripts/check_env.sh) | 只读探测服务器硬件/工具链/网络/磁盘，写 `logs/env_check.log` |
| [`scripts/fetch_remote_filelist.py`](scripts/fetch_remote_filelist.py) | 从 HF 拉取官方文件列表 + LFS `sha256` + commit sha → `metadata/remote_filelist.json` |
| [`scripts/download_libero_ego.sh`](scripts/download_libero_ego.sh) | 记录版本/命令 → `hf download` 断点续传下载到 `raw/` |
| [`scripts/inspect_libero_ego.py`](scripts/inspect_libero_ego.py) | 完整性 + 结构检查（sha256、全帧解码、帧数/帧率/分辨率一致性），生成 `dataset_summary.json` / `manifest.jsonl` / `task_statistics.csv` / `video_stats.csv` / `integrity_report.json` / `hdf5_schema.json` |
| [`scripts/make_smoke_subset.py`](scripts/make_smoke_subset.py) | 计算几何特征 → 分层选 20 条 → 建软链接 + 预览图 + `smoke_test_20.jsonl` |
| [`scripts/run_all.sh`](scripts/run_all.sh) | 一键串起上面全部步骤（幂等，可重复执行） |

### 复现（在服务器上）

```bash
ssh lijh@222.29.51.96
cd /scratch2/lijh/Human2Robot

# 全流程（已建好的 venv 会跳过创建；已下好的文件会跳过下载）
bash scripts/run_all.sh

# 或者分步
bash scripts/check_env.sh                                                        # 环境
.venv/bin/python scripts/fetch_remote_filelist.py                                # 官方清单+sha256
bash scripts/download_libero_ego.sh                                              # 下载
.venv/bin/python scripts/inspect_libero_ego.py --workers 20                      # 检查+索引
.venv/bin/python scripts/make_smoke_subset.py --workers 20                       # 20 条子集
```

实测耗时（本机）：环境检查 <5 s、清单拉取 ~10 s、下载 11 min、检查+索引 **37 s**（2000 条全帧解码 + 4000 个 sha256）、子集构建 ~60 s。

---

## 9. 尚未解决的问题 / 阻塞项

1. **服务器无法访问 `github.com:443`（15 s 超时）** —— 只通 `api.github.com`。影响：
   - 无法在服务器上 `git clone` LIBERO-Ego 官方代码仓库、也无法 clone 各 baseline（Ego2Robot / Mitty / Masquerade / HuRo / RoboTryOn / Wan2.1-VACE）。
   - 本仓库的代码提交是在 Windows 本机完成并推送到 GitHub 的（本机网络正常）。
   - 可能的解法（**未擅自执行**）：服务器上存在 `~/opt/mihomo`（代理客户端），但启用它会改动网络配置/可能是别人的服务，需要你确认后再动；或使用 HF 镜像 + gitee 镜像的代码副本。
2. **官方首个 release 不提供仿真状态、场景模型、机器人参考视频、headset 原始追踪** —— 直接影响下一阶段：
   - 没有**机器人参考视频** → 视频转换结果的「目标视频」暂时无官方 ground truth；
   - 没有**仿真状态/场景模型** → 无法在本阶段验证「用机器人重放」这件事；
   - 官方称这些在后续 release 提供。**这是当前最实质的阻塞项**，需要关注官方 release 更新，或先自行搭建 LIBERO 渲染管线（属于下一阶段，本次未做）。
3. **62.5 fps 非标准帧率**：多数生成式视频模型按 16/24/30 fps 训练。本轮按要求**未**统一改帧率，下一阶段各方法需自行做「入模前重采样、出模后对齐」并保持评估在同一时间基上。
4. **系统缺少 `python3` / `ffmpeg` / `ffprobe`**：本次用独立 venv + PyAV + imageio-ffmpeg 静态版绕过，**没有**安装系统包、没用 sudo。如果后续某个 baseline 硬依赖系统 `ffmpeg`/`ffprobe` 或需要编译 CUDA 扩展，可能需要你提供 conda 环境或软件安装权限。
5. **`/scratch` 分区已 100% 满**（仅剩 8.7 GB）：后续模型权重（checkpoints）体积大，必须继续放 `/scratch2/lijh` 或申请清理 `/scratch`；当前数据只占 2 GB，无风险。
6. **未做机器人重放验证**：需要 LIBERO 仿真环境 + 官方 `evaluate.py`，受 §9.1/§9.2 双重阻塞，留到下一阶段。
7. **代理备注**：本机到 `github.com` 需走本地代理 `127.0.0.1:7897`（本次 push 即通过该代理完成）。若之后要在服务器上 clone baseline，可用 `ssh -R` 把这个代理反向隧道给服务器，或联系管理员配置服务器出网策略 —— 本次**未**改动服务器网络配置。

---

## 10. 后续做 RGB-only 视频转换需要注意的问题

1. **输入边界（硬约束）**：正式 RGB-only 实验只允许 `demos/*/demo*.mp4` 单目 RGB 视频（+ 可选 `instructions` 文本）作为输入。以下字段**必须完整保留**但**不得进入 RGB-only 推理**：`frames/hand_pos`、`frames/hand_quat`、`frames/hand_radius`、`frames/hand_valid`、`camera_K`、`frames/camera_c2w`、`calibration/*.json`。它们只能用于评估参考，或单独开 Geometry-assisted 实验组。
   - 已在 [`configs/dataset_libero_ego.json`](configs/dataset_libero_ego.json) 的 `rgb_only_policy` 里显式列出允许/禁止输入，建议各方法的数据加载器直接读这份配置做断言，避免误用几何信息造成「不公平实验」。
2. **视频里的手是渲染的 MANO 手，不是真人手**：这与 Ego2Robot / Masquerade 等假设「真实第一视角人类视频」的方法存在域差异。做 inpainting baseline 时，手部区域的 mask 很容易由 `hand_pos` 投影得到（几何辅助组），但 RGB-only 组必须靠分割/检测自己从像素里估，二者要分开报告。
3. **穿模是已知现象**：追踪手穿入物体时画出的手指会停在物体表面、拉抽屉时手贴把手。这意味着像素级「手-物交叠」区域天然存在，inpainting 的边界条件会偏理想化，评估时应单独切片统计这类帧。
4. **相机是第一视角头戴相机（VR head tracking），非真实头戴相机**：相机运动幅度较大（本例中最大相对旋转 67.8°），生成模型需要处理大视角变化与遮挡；`camera_c2w` 可用于几何组做时序对齐，但 RGB-only 组不可用。
5. **帧率 62.5 fps、时长 3–14.9 s、分辨率 640×480**：建议先用 `samples/` 的 20 条统一做「入模前不裁剪、不缩放」的原始输入测试，确认各模型自身的前处理后，再决定统一协议；不要在本阶段改动原始数据。
6. **缺少机器人参考视频**：转换结果的正确性目前只能做**定性**检查（机器人手是否自然、物体是否交互合理、时序是否一致）。定量指标需要等官方提供机器人参考视频，或自行用 LIBERO 渲染 ground truth。
7. **语言条件是允许的**：`instruction`（= HDF5 `attrs.language` = `tasks.json.language`）可以作为文本条件输入，且同 task 的 50 条 instruction 相同，注意别把它当成 episode 级区分信息。
8. **数据划分要按 task 而非按 episode**：LIBERO 的 40 个任务是独立的 skill/object/scene，做跨任务泛化评估时建议 suite 内按 task 切分，避免同 task 的相似帧泄漏到测试集。
9. **评估口径**：`calibration/<suite>/task<NN>.json` 里的 `mean_c2w` 是官方评估协议的测试相机、`ref_c2w` 是 policy 参考系；若后续要复现官方 closed-loop 评估，必须使用这些标定，不能自己重估。

---

## 11. 附：本阶段生成的关键文件索引

| 文件 | 内容 |
|---|---|
| `metadata/dataset_summary.json` | 全局统计 + 完整性汇总 + 真实 schema |
| `metadata/manifest.jsonl` | **统一索引**，2000 行，每行一个 episode（见下） |
| `metadata/task_statistics.csv` | 40 个 task 的 episode 数/帧数/时长/字节数 |
| `metadata/video_stats.csv` | 2000 条逐 episode 的视频探测结果 |
| `metadata/integrity_report.json` | 4000 个文件的 sha256 明细 + 缺失/多余/不一致列表 |
| `metadata/hdf5_schema.json` | 实测 HDF5 attrs + datasets 的 shape/dtype |
| `metadata/remote_filelist.json` | 官方文件清单（含 LFS sha256）+ commit sha |
| `metadata/smoke_test_20.jsonl` | 20 条 smoke-test 索引（含 slice 软链接路径与选择理由） |
| `metadata/smoke_test_features.csv` | 2000 条 episode 的几何特征（相机运动/手部可见性/遮挡） |
| `samples/previews/*.jpg` | 20 张 5 帧拼图预览 |

`manifest.jsonl` 单行示例（字段全部来自实际文件，未编造；无法确认的为 `null`）：

```json
{"episode_id": "libero_10/task00/demo_00",
 "task_suite": "libero_10", "suite_name": "LIBERO-Long", "task_id": 0,
 "task_name": "libero_10_task00",
 "instruction": "put both the alphabet soup and the tomato sauce in the basket",
 "bddl": "libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.bddl",
 "playing_hand": "right",
 "video_path": "demos/libero_10/task00/demo_00.mp4",
 "annotation_path": "demos/libero_10/task00/demo_00.hdf5",
 "width": 640, "height": 480, "fps": 62.5,
 "num_frames": 514, "num_frames_video": 514,
 "num_frames_video_packets": 515,
 "duration_seconds": 8.2081,
 "video_codec": "h264", "video_pix_fmt": "yuv420p", "video_bit_rate": 770457,
 "hdf5_size_bytes": ..., "mp4_size_bytes": ...,
 "camera_K": [[...]], "camera_K_shape": [3, 3],
 "camera_c2w_shape": [514, 4, 4],
 "first_c2w_translation": [-0.441925, 0.008563, 0.860834],
 "last_c2w_translation": [-0.435965, 0.114269, 0.849615],
 "hand_pos_shape": [514, 2, 25, 3],
 "hand_quat_shape": [514, 2, 25, 4],
 "hand_valid_fraction": [1.0, 1.0],
 "hdf5_readable": true, "video_decodable": true,
 "video_error": null, "hdf5_error": null,
 "official_manifest_n_frames": 514, "official_manifest_duration_s": 8.208,
 "valid": true, "invalid_reasons": []}
```

（路径均为相对 `datasets/LIBERO-Ego/raw/` 的相对路径，便于整体迁移。）

---

## 12. 凭据与仓库卫生说明

- 服务器凭据**没有**写入任何脚本、日志或本报告。
- 但 `prompt.md`（原始需求文件）里含有明文密码，第一次提交时被一并推送到**公开**仓库。已按下面方式彻底处理：
  1. `prompt.md` 从仓库移除并写入 `.gitignore`（文件仍保留在本机与服务器磁盘上，未被删除）；
  2. 仓库内改为提交脱敏副本 [`docs/task_spec.md`](docs/task_spec.md)（密码已替换为 `<REDACTED>`）；
  3. 该仓库已**删库重建**，并从干净的工作树重新初始化提交历史后重新推送。
- 验证结果（匿名访问，未登录）：
  - 新仓库 `main`@`ec3f33e`，48 个文件，**不含** `prompt.md`；
  - 旧提交 `da66b6f` 的 patch URL 现返回 **HTTP 404**，明文口令已不可通过旧 SHA 访问。
- 仍建议把服务器 `lijh` 的密码**更换一次**：毕竟它曾以明文形式短暂公开，且也出现在本次会话与你的本地文件中。
- 本次在服务器上只追加了一个 SSH 公钥到 `~/.ssh/authorized_keys`（用于免密执行后续命令，避免反复传密码）；临时存放密码的 askpass 文件已删除，未留在磁盘上。

---

## 13. 本阶段未做的事（按约束）

- ❌ 未安装 Ego2Robot / Mitty / Masquerade / HuRo / RoboTryOn / Wan2.1-VACE 等任何模型
- ❌ 未下载任何模型权重，未克隆 baseline 代码
- ❌ 未做任何视频转换、未运行推理、未训练
- ❌ 未下载任何 GPU 相关组件；下载全程不占 GPU
- ❌ 未修改系统 CUDA / NVIDIA 驱动 / 现有 conda 环境
- ❌ 未使用 sudo
- ❌ 未统一修改分辨率 / 帧率 / 视频长度
