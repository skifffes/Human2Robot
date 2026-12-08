# Phase 3 — Mitty 复现报告（LIBERO-Ego，RGB-only）

> 日期：2026-12-08 13:09–16:00（UTC+8）　服务器：5×A40(46 GB)，CentOS 7 / glibc 2.17
> 目标：用 Mitty **官方代码 + 官方预训练权重**把 LIBERO-Ego 人类视频转成机器人视频，并与 Ego2Robot 对照。
> 截至 16:00 的真实进度：**官方 pipeline 全链路跑通，slot 15 已生成真实视频**；另两条（13/14）未跑（时间用尽，见 §8）。

---

## 0. 结论摘要

| 项 | 状态 | 证据 |
|---|---|---|
| 官方源码 | ✅ | `showlab/Mitty` @ `main`（clone 于 13:22） |
| 官方权重 | ✅ | `showlab/Mitty_Model/epic_5B.ckpt`，1 706 383 105 B |
| 基础模型 | ✅ | `Wan-AI/Wan2.2-TI2V-5B-Diffusers`，31.85 GB，28 文件，全部校验通过 |
| 独立环境 | ✅ | `environments/mitty/`（torch 2.6.0+cu124 / diffusers 0.35.2 / transformers 4.48.1） |
| 单条生成 | ✅ **成功** | `outputs/mitty/rgb_only/slot15/infer_samples/batch_0.mp4`，81 帧 |
| 机器人是否出现 | ✅ 是（机械臂+夹爪，非 Panda） | 见 §6 |
| 三条样例 | ❌ 只完成 1 条 | 见 §8 |
| 显存 / 耗时 | 峰值 **45.4 GB** / 生成 83 s（50 步） | §5 |

**一句话**：Mitty 在 LIBERO-Ego 上确实能把人手的像素**换成一条机械臂**，任务时序基本跟随；但结构有变形、抓取物有涂抹，
属于「能生成、但质量不适合直接当训练数据」的状态。

---

## 1. 官方资源核实（不只看论文）

### 1.1 源码与配置的真实情况

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/showlab/Mitty`（44 MB） |
| 入口 | `_scripts/inference.sh` → `src/wan2_inference_plus.py` |
| 配置 | `_configs/inference.yaml`（**注意不是** `configs/`，脚本默认值又是第三个路径 `configs/inference_config.yaml`） |

**README / 脚本 / 实际文件的偏差（都已核实）**：

1. `inference.sh` 里写 `--config=./configs/inference.yaml`，仓库里只有 `_configs/`，而 `main()` 默认 `configs/inference_config.yaml`。
   **三处路径互不一致**，必须显式传 `--config`（我们传绝对路径，见 §7 的 patch 说明）。
2. **仓库没有自包含 demo**：`assets/` 只有论文插图，无示例输入视频。所以第一条测试视频直接用 slot 15。
3. `.ckpt` 不是完整模型：`_load_lora_from_ckpt()` 只取 `transformer_processor`（LoRA r=96，`lora_alpha=96`，
   `target_modules=[to_k,to_q,to_v,to_out.0]`）+ `patch_embedding_extra`。

### 1.2 权重仓库实际文件（HF API 核实）

| 文件 | 大小 | 用途 |
|---|---|---|
| `epic_5B.ckpt` | 1.59 GB | **本次使用**（第一视角 EPIC 系列 + 5B） |
| `HumanAndRobot_5B.ckpt` | 1.59 GB | 人机混合场景 |
| `epic_14B.ckpt` | 3.52 GB | 需 14B 基础模型，未跑 |
| `Human2Robot_14B.ckpt` | 3.52 GB | 同上 |

`_configs/inference.yaml` 的 `model_id: "/Path/to/Wan2.2-TI2V-5B-Diffusers"` 明确了基础模型是
**Wan2.2-TI2V-5B 的 diffusers 格式**（不是 Wan2.1、不是 1.3B）。

> 服务器上原本存在 `/scratch/lijh/SkillHandoffBench/assets/models/Wan2.2-TI2V-5B`（14 GB），
> 但那是**原始格式且缺少 DiT 主干**（只有 VAE + T5），不能给 diffusers 加载，因此未复用。

---

## 2. 环境（`environments/mitty/`）

为满足「不污染 Ego2Robot 环境」且省掉 2.5 GB torch 重下：

```bash
cp -a environments/ego2robot environments/mitty
rm -f environments/mitty/lib/python3.12/site-packages/sitecustomize.py   # 去掉 Ego2Robot 的 numpy/chumpy 垫片
```

| 包 | 版本 | 备注 |
|---|---|---|
| torch | 2.6.0+cu124 | 沿用 Phase 2（官方要求 2.5.1，2.6 实测可用） |
| **diffusers** | **0.35.2** | 官方写 0.33.0，但 0.33 **没有 `AttentionMixin`**，`models/wan2/transformer_wan.py` 直接 import 失败 → 升到 0.35.2 |
| peft | 0.17.1 | diffusers 0.35.2 要求 ≥0.17 |
| transformers | 4.48.1 | 官方版本（`UMT5EncoderModel`） |
| decord | 0.6.0 | 官方依赖；cp312 wheel 实际可用 |
| wandb | 0.20.1 | 新版需 Go 编译 → 必须 `--only-binary=:all:` |

**无 FlashAttention / 无 Triton / 无 CUDA 扩展**：Mitty 走 diffusers 的 `ConditionAttnProcessor2_0`（PyTorch SDPA）。

**三个必须的环境变量**（都写进了 `scripts/mitty/run_infer.sh`）：

| 变量 | 原因 |
|---|---|
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | torch 2.6 默认 `weights_only=True`，加载含 `omegaconf.DictConfig` 的 ckpt 直接报 `WeightsUnpickler error` |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 峰值 45.4 GB，碎片化会 OOM |
| `PYTHONNOUSERSITE=1` | 服务器 `~/.local` 里有 huggingface_hub 1.2.3，会遮蔽环境内版本并导致下载报「not on huggingface.co」 |

---

## 3. 网络：本轮最大的工程成本

| 事实 | 证据 |
|---|---|
| 服务器**无外网** | github / hf-mirror / huggingface / pypi 全部 `000` |
| 本机代理可达 hf-mirror | 单连接 11.7 MB/s；huggingface.co 直连 `000` |
| 建立 **SSH 反向隧道** | `ssh -N -R 7897:127.0.0.1:7897` → 服务器侧实测 8.6 MB/s |

> 隧道只监听服务器 `127.0.0.1:7897`，不对外开端口，不改任何系统配置，SSH 断开即失效。

**下载方案演进**（都被实测否定后收敛）：

1. `snapshot_download`：~3–4 MB/s，且被用户级 hub 遮蔽时报 `Distant resource does not seem to be on huggingface.co`。
2. `hf download --max-workers 8`：卡在 0.02 GB / 10 min。
3. **最终：按字节区间 24–40 路并发 `curl` + 事后拼接校验** → 聚合 8–9 MB/s，
   31.85 GB 基础模型约 95 分钟（中途多次个别分片静默失败，需反复 resume）。
   `scripts/mitty/finalize_download.py` 负责按 `part_<offset>` 顺序拼接并校验字节数。

---

## 4. 输入适配（严格 RGB-only）

`scripts/mitty/prep_input.py`：

| 项 | LIBERO-Ego | Mitty 要求 | 处理 |
|---|---|---|---|
| 分辨率 | 640×480 | 224×416 (H×W) | 等比放大到 416×312 后**中心裁剪**到 416×224 |
| 帧率 | 62.5 fps | 24 fps | 输出 24 fps |
| 帧数 | 293 帧(4.69 s) | 81 帧 | **全片均匀采样 81 帧** |
| 时长 | 4.69 s | 81/24 = 3.375 s | 播放 **1.39×**（已记录） |
| Prompt | 任务描述 | 无官方模板 | `pick up the salad dressing and place it in the basket` |
| 首帧 | — | 可选 | 空目录 → `use_first=False`（官方支持） |

未使用任何手部关节、相机内外参、calibration、物体位姿，也未把 Ego2Robot 输出喂给 Mitty。

---

## 5. 推理配置与开销

```
height 224 / width 416 / num_frames 81 / fps 24
guidance_scale 5.0 / seed 1234 / UniPCMultistepScheduler(flow_shift=5) / 50 steps
LoRA: epic_5B.ckpt (r=96)
```

| 指标 | 值 |
|---|---|
| 峰值显存 | **45 382 MiB (45.4 GB)** — 单卡 A40 44.34 GiB 可用，**几乎顶格** |
| 生成耗时 | **83 s**（50 步，1.68 s/it） |
| 端到端（含加载） | ≈ 3 min |
| 输出 | 81 帧，24 fps，3.375 s，单帧 416×672（官方把 3 个面板**纵向**拼接） |

**显存说明**：官方 `configure_model()` 用 fp32 加载 text_encoder + transformer（5B 规模 ≈20+21+2.7 GB），
在 46 GB 卡上必 OOM。我们打了 `patches/0101-mitty-inference-bf16.patch`，**只把 dtype 改成 bfloat16**，
模型结构、权重、LoRA 全部不变。

> 实测教训：0–3 号 GPU 上各有一个 25 GB 的他人进程，bf16 下仍需 45 GB → 必须独占一张卡。
> 前两次 OOM 都是因为共享 GPU，不是模型本身放不下。

---

## 6. 生成结果检查（slot 15）

产物：`outputs/mitty/rgb_only/slot15/infer_samples/batch_0.mp4`
（官方脚本输出格式：**上=输入人手 / 中=生成 / 下=GT 占位**，因为 `video_root2` 指向同一个目录）

**客观指标**（`scripts/mitty/inspect_output.py`）：

| 指标 | 值 | 含义 |
|---|---|---|
| 帧数 / fps / 时长 | 81 / 24 / 3.375 s | 与配置一致 |
| flicker（相邻帧平均差） | 6.95 | 无剧烈闪烁（**只统计生成面板**，224×416） |
| motion_energy（相对首帧） | 21.11 | 画面有实质变化（不是静止图） |
| black_frames | 0 | 无黑帧/退化输出 |
| luma 范围 | 127.4 – 139.2 | 亮度稳定 |

**逐项对照（prompt §8 的 10 条）**：

| # | 检查项 | 结论 |
|---|---|---|
| 1 | 人手是否被替换为机器人 | **部分成功**：人手被抹掉，出现灰白色机械臂+夹爪结构 |
| 2 | 是否为夹爪/真实形态 | 是**机械夹爪**，但**不是 Franka Panda**，形态接近两指夹爪 |
| 3 | 机械臂是否结构变形 | **有明显变形**：小臂呈块状、关节不清晰、末帧出现糊状结构 |
| 4 | 夹爪是否接触绿色瓶子 | 目视在抓取阶段靠近瓶子，但**无三维真值，标记为未评估** |
| 5 | 抓取/搬运/释放时序 | **基本跟随**：靠近→抓取→移向篮子，节奏与原视频一致 |
| 6 | 瓶子是否被误删/变形/移位 | **有涂抹与轻微变形**，瓶子在部分帧轮廓发虚 |
| 7 | 篮子/桌面/背景是否被改写 | 背景基本保留，**篮子边缘有重绘痕迹** |
| 8 | 原始相机运动是否保留 | 基本保留（画面整体位移与源一致） |
| 9 | 闪烁/机器人消失/物体瞬移 | 无黑帧、无整段消失；局部有非刚性抖动 |
| 10 | 时长与任务过程一致 | 3.375 s 覆盖完整抓放（源 4.69 s，1.39× 加速） |

**因此**：这是「能生成机器人、时序合理，但结构保真度不足」的结果，**不等于** Human-to-Robot 转换质量达标。

**媒体**：
- `docs/phase3_mitty_report/media/batch_0.mp4` — 官方原始输出
- `docs/phase3_mitty_report/media/mitty_robot_only_slot15.mp4` — 只裁出生成面板
- `docs/phase3_mitty_report/media/compare_slot15.mp4` — 自上而下：原视频 / **Ego2Robot canonical** / Mitty，
  按归一化时间对齐、按相同空间裁剪缩放（`compare_slot15.json` 记录了三者取的帧号与裁剪窗口）
- `compare_sheet_slot15.jpg`、`contact_zoom_slot15.jpg` — 关键帧与接触区域放大

---

## 7. 与 Ego2Robot 的对照

| 维度 | Ego2Robot B（RGB-only） | Mitty（RGB-only） |
|---|---|---|
| 方法 | 显式几何：WiLoR→重定向→IK→MuJoCo 渲染→深度合成 | 扩散生成：像素级 human→robot |
| 机器人形态 | **确实是 Panda**（官方 URDF 渲染） | 生成的机械臂，**非 Panda** |
| 度量指标 | 有效率 90.6%（slot15）/ 90.1%（slot13），canonical | **不适用**（prompt §10 明确不可直接比） |
| 结构稳定性 | 高（渲染有物理约束） | 中低（有变形/涂抹） |
| 物体/背景保留 | 高（只替换手臂像素） | 中（篮子/瓶子被重绘） |
| 显存 | 13.35 GB（canonical, depth_stride=1 冷跑峰值） | **45.4 GB** |
| 单条耗时 | 120–170 s（含基座搜索+IK+渲染） | 83 s 生成 + ~2 min 加载 |

**结论**：两者在本数据上都不是「可直接用于训练」的质量；Ego2Robot 胜在形态真实与背景保真，
Mitty 胜在无需标定/无需三维、端到端像素生成。

---

## 8. 未完成项（按 16:00 硬停时的真实状态）

1. **slot 13 / 14 未跑**。原因：31.85 GB 基础模型下载耗时 ≈95 min（网络 8–9 MB/s + 多次分片失败重试），
   直到 15:24 才就绪，之后只够跑一条。三条共用同一模型与配置，重跑命令与 slot 15 完全一致（换 `--config` 与 `--ckpt` 即可）。
2. **HTML 报告未生成**：`scripts/mitty/build_report_html.py` 已写好但未运行（时间用尽）。
   本报告的媒体文件已放进 `docs/phase3_mitty_report/media/`，可直接在 GitHub 上打开。
3. ~~`compare_slot15.mp4` 的面板切分~~：**已修复**。官方输出是 416×672 的**纵向**三拼，现在
   `split_panels()` 会断言 `h == 224*3, w == 416` 并取中间 224 行；`inspect_output.py` 也只统计该面板
   （上面 §6 的指标已按修正后的面板重算）。对比视频的三行是**上下**堆叠，且原视频与 Ego2Robot 都按与
   Mitty 输入一致的方式**中心裁剪**后缩放，不再拉伸。
4. 未做 prompt 搜索、未跑 14B、未做定量接触评估（无真值）。

---

## 9. 复现命令

```bash
cd /scratch2/lijh/Human2Robot
# 0) 网络（服务器无外网时才需要）
ssh -N -R 7897:127.0.0.1:7897 lijh@222.29.51.96 &
export HTTPS_PROXY=http://127.0.0.1:7897
# 1) 权重（若未下载）
python -c "from huggingface_hub import snapshot_download as s; s('Wan-AI/Wan2.2-TI2V-5B-Diffusers', local_dir='checkpoints/mitty/base_wan22_ti2v_5b')"
# 2) 输入适配
.venv/bin/python scripts/mitty/prep_input.py --video outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34/video_L.mp4 \
  --out-dir outputs/mitty/rgb_only/inputs/human_slot15 --name slot15_libero_object_task02_demo_34 \
  --caption "pick up the salad dressing and place it in the basket"
# 3) 推理（必须独占一张 46 GB 卡）
bash scripts/mitty/run_infer.sh configs/mitty/inference_slot15.yaml \
  checkpoints/mitty/Mitty_Model/epic_5B.ckpt slot15 4
# 4) 客观指标 + 对比
.venv/bin/python scripts/mitty/inspect_output.py \
  --video outputs/mitty/rgb_only/slot15/infer_samples/batch_0.mp4 --out-dir outputs/mitty/rgb_only/slot15 --name slot15
```

---

## 10. 版本与改动记录

| 项 | 值 |
|---|---|
| Mitty 源码 | `repositories/mitty`（`git clone --depth 1`，2026-12-08 13:22） |
| Mitty 权重 | `checkpoints/mitty/Mitty_Model/epic_5B.ckpt`，1 706 383 105 B |
| 基础模型 | `checkpoints/mitty/base_wan22_ti2v_5b/`（28 文件，32.6 GB，逐个校验字节数） |
| 环境 | `environments/mitty/`：py3.12 / torch 2.6.0+cu124 / diffusers 0.35.2 / peft 0.17.1 / transformers 4.48.1 |
| 代码补丁 | `patches/0101-mitty-inference-bf16.patch`（fp32→bf16，仅为显存） |
| 新增脚本 | `scripts/mitty/{prep_input,inspect_output,make_compare,build_report_html,finalize_download}.py`、`run_infer.sh` |
