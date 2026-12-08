# Phase 3 — Mitty 复现报告（LIBERO-Ego，RGB-only）

> 日期：2026-12-08　服务器：5×A40(46 GB)，CentOS 7 / glibc 2.17
> 上游：`showlab/Mitty @ e41e3784f819e39e05616040bc635426bddb0581`
> 目标：用 **官方代码 + 官方预训练权重**把 LIBERO-Ego 人类视频转成机器人视频，并与 Ego2Robot 直接对照。
> 只做推理；不训练、不搜索 prompt、不做生成后修补、不改 Ego2Robot 算法。

---

## 0. 摘要

| 项 | 状态 |
|---|---|
| 官方源码 | ✅ `e41e3784…`，工作树 = 上游 + 1 个仅改 dtype 的补丁（已验证，见 §3） |
| 官方权重 | ✅ `epic_5B.ckpt`，1 706 383 105 B |
| 基础模型 | ✅ `Wan2.2-TI2V-5B-Diffusers`，31.85 GB / 28 文件，逐个校验字节数 |
| 独立环境 | ✅ `environments/mitty/`：py3.12、torch 2.6.0+cu124、diffusers 0.35.2、peft 0.17.1、transformers 4.48.1 |
| 成功推理 | ✅ **3/3**（slot15 / slot13 / slot14），全部 `exit=0`、产物解码校验通过 |
| 进程峰值显存 | **27 474 MiB ≈ 26.8 GiB**（三次运行一致） |
| 单条端到端 | 149 / 160 / 161 s（去噪 82 s + 加载 67–79 s） |
| 与 Ego2Robot 对照 | ✅ 三条都用 canonical 结果对照 |

**结论**：Mitty 能在这批数据上把人手换成**一条机械臂**并大致跟随抓放时序，但机械臂结构在多数帧有变形、
夹爪形态不稳定、篮子与瓶子被局部重绘。作为「忠实复现官方方法」是成立的；作为「可训练数据」不合格。
Ego2Robot canonical（渲染式）在形态与背景保真上明显更好，但需要标定/几何流程。

---

## 1. 官方资源核实（不只依赖论文）

### 1.1 源码与配置的实际状态

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/showlab/Mitty`，44 MB |
| 固定 commit | `e41e3784f819e39e05616040bc635426bddb0581`（2026-01-14） |
| 入口 | `_scripts/inference.sh` → `src/wan2_inference_plus.py` |

**README / 启动脚本 / 实际文件的偏差（都踩过）**：

1. `inference.sh` 写 `--config=./configs/inference.yaml`，仓库里只有 `_configs/inference.yaml`，
   而 `main()` 的默认值是第三个路径 `configs/inference_config.yaml`。**三处互不一致**，
   必须显式传 `--config`（本项目由 `run_infer.sh` 从模板渲染再传绝对路径）。
2. **没有自包含 demo**：`assets/` 只有论文插图，无示例输入视频，首条测试直接用 slot 15。
3. `.ckpt` 不是完整模型：`_load_lora_from_ckpt()` 只取 `transformer_processor`（LoRA r=96、
   `lora_alpha=96`、`target_modules=[to_k,to_q,to_v,to_out.0]`）+ `patch_embedding_extra`。

### 1.2 权重仓库（HF API 核实）

| 文件 | 大小 | 用途 |
|---|---|---|
| `epic_5B.ckpt` | 1.59 GB | **本次使用**（第一视角 EPIC 系列 + 5B） |
| `HumanAndRobot_5B.ckpt` | 1.59 GB | 人机混合 |
| `epic_14B.ckpt` / `Human2Robot_14B.ckpt` | 3.52 GB | 需 14B 基础模型，未跑 |

`_configs/inference.yaml` 的 `model_id: "/Path/to/Wan2.2-TI2V-5B-Diffusers"` 明确了基础模型是
**Wan2.2-TI2V-5B 的 diffusers 格式**（不是 Wan2.1、不是 1.3B、不是 14B）。

> 服务器上原有的 `/scratch/lijh/SkillHandoffBench/assets/models/Wan2.2-TI2V-5B`（14 GB）是
> **原始格式且缺 DiT 主干**（只有 VAE + T5），无法给 diffusers 加载，因此没有复用。

---

## 2. 环境（`environments/mitty/`）

```bash
cp -a environments/ego2robot environments/mitty          # 独立前缀，省掉 2.5 GB torch 重下
rm -f environments/mitty/lib/python3.12/site-packages/sitecustomize.py   # 去掉 Ego2Robot 的 numpy 垫片
```

| 包 | 版本 | 备注 |
|---|---|---|
| torch | 2.6.0+cu124 | 沿用 Phase 2（官方要求 2.5.1，2.6 实测可用） |
| **diffusers** | **0.35.2** | 官方 requirements 写 0.33.0，但 0.33 **没有 `AttentionMixin`**，`models/wan2/transformer_wan.py` 直接 ImportError |
| peft | 0.17.1 | diffusers 0.35.2 要求 ≥0.17 |
| transformers | 4.48.1 | 官方版本（`UMT5EncoderModel`） |
| decord | 0.6.0 | cp312 wheel 可用 |
| wandb | 0.20.1 | 新版需 Go 编译，必须 `--only-binary=:all:` |

**无 FlashAttention / 无 Triton / 无 CUDA 扩展**：走 diffusers `ConditionAttnProcessor2_0`（PyTorch SDPA）。

**三个必需环境变量**（都固化在 `run_infer.sh` 里）：

| 变量 | 原因 |
|---|---|
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | torch 2.6 默认 `weights_only=True`，ckpt 内含 `omegaconf.DictConfig` → `WeightsUnpickler error` |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 减少碎片 |
| `PYTHONNOUSERSITE=1` | 服务器 `~/.local` 的 huggingface_hub 1.2.3 会遮蔽环境内版本 |

---

## 3. 源码冻结与补丁验证

| 检查 | 结果 |
|---|---|
| `git rev-parse HEAD` | `e41e3784f819e39e05616040bc635426bddb0581` ✅ 与冻结值一致 |
| `git diff` | 只有 `src/wan2_inference_plus.py`，**2 行**（dtype） |
| 反向应用补丁 | `git apply --check -R` **通过** ⇒ 当前树 == 上游 + 该补丁，无未记录修改 |
| 正向应用补丁 | 在干净 HEAD 文件上 `git apply --check` **通过**，应用后 2 处 `bfloat16` |
| 补丁格式 | 已重制为标准 `diff --git a/src/... b/src/...`（`patches/0101-mitty-inference-bf16.patch`） |

> **关于「`torch.load` 在 168 行 vs 上游 152 行」**：以上游原始文件核验，
> `git show HEAD:src/wan2_inference_plus.py | grep -n torch.load` → **168 行**。
> 本补丁是**同长度替换**（2 行替换 2 行），不会造成行号位移，因此不存在未记录的修改；
> 152 行的说法与这个 commit 的实际内容不符。

**启动时校验**（`run_infer.sh` 前置于推理）：上游 SHA 必须等于冻结值、bf16 补丁必须已应用、
配置里 `model_id` 目录必须存在且含 `model_index.json`，否则直接退出 3 并不产生任何成功记录。

---

## 4. 网络（本阶段最大工程成本）

| 事实 | 证据 |
|---|---|
| 服务器无外网 | github / hf-mirror / huggingface / pypi 全部 `000` |
| 本机代理可达 hf-mirror | 单连接 11.7 MB/s；huggingface.co 直连 `000` |
| 建立 SSH 反向隧道 | `ssh -N -R 7897:127.0.0.1:7897` → 服务器侧 8.6 MB/s |

隧道只监听服务器 `127.0.0.1:7897`，不对外开放，不改系统配置，SSH 断开即失效。

下载方案演进（都被实测否定后收敛）：`snapshot_download`（3–4 MB/s，且受用户级 hub 干扰报
`Distant resource does not seem to be on huggingface.co`）→ `hf download`（卡在 0.02 GB）
→ **按字节区间 24–40 路并发 `curl` + 事后拼接校验**（8–9 MB/s，31.85 GB 约 95 分钟）。
拼接与校验：`scripts/mitty/finalize_download.py`。

---

## 5. 输入适配（严格 RGB-only，全部可复算）

`scripts/mitty/prep_input.py` 从**解码后的真实视频**测量，不写死任何样例常数：

| episode | 源帧数 | 源 fps | 源时长 | 采样帧数 | 输出 | 输出时长 | 速度比 |
|---|---|---|---|---|---|---|---|
| slot15 | 117 | 25.0 | 4.68 s | 81 | 416×224@24 | 3.375 s | 1.387× |
| slot13 | 121 | 25.0 | 4.84 s | 81 | 416×224@24 | 3.375 s | 1.434× |
| slot14 | 136 | 25.0 | 5.44 s | 81 | 416×224@24 | 3.375 s | 1.612× |

- 全片均匀采样 81 帧（覆盖完整任务弧），输出 24 fps；因此播放比源视频快，倍率如上（逐条实测）。
- 空间：等比放大后**中心裁剪**到 416×224（相当于裁掉上下约 28%），不做非等比拉伸。
- 逐帧映射 `frame_map_src_index`、裁剪窗口 `crop_xywh`、时长均写入
  `outputs/mitty/rgb_only/<ep>/<slug>.json`。
- Prompt 用数据集原始任务描述（上游无模板）：slot15/13 为 salad dressing，slot14 为 alphabet soup。
- `first_root: null`（从模板渲染），确保没有使用机器人首帧条件；`video_root2` 用同一人类视频仅作展示占位。

**未使用**：手部关节、相机内外参、calibration、物体位姿、Ego2Robot 输出。

---

## 6. 推理配置与资源开销

```
height 224 / width 416 / num_frames 81 / fps 24
guidance_scale 5.0 / seed 1234 / UniPCMultistepScheduler(flow_shift=5) / 50 steps
LoRA epic_5B.ckpt (r=96) / bf16 加载（仅显存所需，结构不变）
```

每次运行独立记录（`logs/mitty/run_<run_id>.json`，含 GPU、基线显存、进程峰值、整卡峰值、退出码、产物校验）：

| episode | 端到端 | 去噪 | 加载(推算) | **进程峰值** | 整卡峰值 | 运行前整卡 | GPU |
|---|---|---|---|---|---|---|---|
| slot15 | 149 s | 82 s | 67 s | **27 474 MiB** | 27 483 MiB | 1 MiB | 1 |
| slot13 | 160 s | 82 s | 78 s | **27 474 MiB** | 27 484 MiB | 4 MiB | 2 |
| slot14 | 161 s | 82 s | 79 s | **27 474 MiB** | 27 483 MiB | 1 MiB | 3 |

**单位**：27 474 MiB = 26.83 GiB ≈ 28.8 GB。

> 上一版报告的 **45 382 MiB 是「整卡」峰值且被同卡其他用户进程污染**（当时卡上另有 25 GB 的他人进程）。
> 本表是三次成功运行、每次按本次 Python 进程 PID 采样得到的**进程级**峰值，三次完全一致。
> 之前的两次 OOM 都是共享 GPU 导致，不是模型放不下。

显存适配：官方 `configure_model()` 用 fp32 加载 text_encoder + transformer（5B 规模 ≈20+21+2.7 GB），
46 GB 卡上放不下；`patches/0101` 只把 **dtype 改成 bfloat16**。

---

## 7. 生成结果检查

> 可浏览页面：`docs/phase3_report/index.html`（与 Phase 2 同样的形式：一个 index.html + 相对路径 media/）。

官方输出格式固定：**上=输入人手 / 中=生成机器人 / 下=GT 占位**（416×672 纵向三拼）。
展示用的「Mitty 单独视频」是从中裁出的中间 224 行，未做任何后处理。

客观指标（只统计**生成面板**，`scripts/mitty/inspect_output.py`）：

| episode | 帧数 | 分辨率 | flicker | motion_energy | black_frames |
|---|---|---|---|---|---|
| slot15 | 81 | 224×416 | 6.53 | 21.00 | 0 |
| slot13 | 81 | 224×416 | 6.05 | 23.74 | 0 |
| slot14 | 81 | 224×416 | 7.17 | 29.23 | 0 |

> `flicker` = 相邻帧平均像素差（0–255），只是数值，**不等于**主观闪烁严重程度；
> `black_frames=0` 只说明没有整帧退化，**不代表**机器人从未消失或结构始终正确。

逐项对照（prompt §8 的 10 条）：

| # | 检查项 | 结论（三条一致） |
|---|---|---|
| 1 | 人手是否被替换为机器人 | **部分成功**：出现灰白色机械臂结构 |
| 2 | 是否为夹爪/真实形态 | 两指夹爪雏形，**不是 Franka Panda**，形态不稳定 |
| 3 | 机械臂结构变形 | **明显**：小臂块状、关节边界模糊，部分帧结构断裂/粘连 |
| 4 | 夹爪是否接触绿色瓶子 | 目视靠近，**无真值，未评估** |
| 5 | 抓取/搬运/释放时序 | **基本跟随**（靠近→移动→接近篮子） |
| 6 | 瓶子是否被误删/变形/移位 | **有涂抹与变形**，部分帧轮廓发虚 |
| 7 | 篮子/桌面/背景 | 桌面基本保留，**篮子边缘被重绘** |
| 8 | 相机运动 | 基本保留 |
| 9 | 闪烁/消失/瞬移 | 无整帧退化，但局部有非刚性抖动 |
| 10 | 时长与任务过程 | 3.375 s 覆盖全片（源 4.68/4.84/5.44 s，1.39/1.43/1.61×） |

**典型失败模式**（如实记录，未修补）：

- **结构断裂**：机械臂在帧间出现块状拼接，夹爪开合时形状不稳定；
- **物体涂抹**：手与物体接触区域被重新合成，瓶子/篮子边缘被「画」过去；
- **时序正确但空间不精确**：动作顺序对，接触点位置不精确（无真值，只能目视）。

---

## 8. 与 Ego2Robot 对照

对照统一使用 **Ego2Robot canonical**（焦距修正 + 判手修正 + `depth_stride=1`，三条都已跑，质量门全 PASS）：

| 维度 | Ego2Robot canonical | Mitty epic_5B |
|---|---|---|
| 路线 | 显式几何：手部重建 → 重定向 → IK → MuJoCo 渲染 → 深度合成 | 扩散生成：视频条件 + 文本 → 直接生成像素 |
| 输入 | RGB | RGB + 任务文本 |
| 机器人形态 | **真正的 Franka Panda**（官方 URDF） | 生成的机械臂，**非 Panda** |
| 结构稳定性 | 好 | 差（见 §7） |
| 物体/背景保留 | 好（只替换手臂像素） | 一般（篮子/瓶子重绘） |
| 有效率 | 90.6 % / 90.1 % / 87.5 %（slot15/13/14） | 不适用（内部 valid_rate 不可比） |
| 显存 | 13.35 GB（canonical 冷跑峰值） | 27 474 MiB ≈ 28.8 GB（进程峰值） |
| 单条耗时 | 约 3–4 min（七阶段） | 149–161 s（含加载） |

对照媒体：`docs/phase3_report/media/compare_<ep>.mp4`，自上而下三条，
按归一化时间对齐到 96 帧，空间上三条都按 Mitty 输入的方式中心裁剪（不拉伸）。
`compare_<ep>.json` 记录了各自取用的源帧号、裁剪窗口与真实时长。

---

## 9. 本轮工程化修复（相对上一版）

| 编号 | 问题 | 修复 |
|---|---|---|
| P0-1 | `run_infer.sh` 只 `echo` 状态，失败也返回 0 | 真实退出码透传；前置校验（配置/权重/模型/环境/上游 SHA/补丁）；产物存在+**可解码**+**非旧文件**校验；每次运行独立 `run_id` 日志；失败不写成功记录 |
| P0-2 | 显存日志混入他人进程与多次运行 | 每次运行独立 `vram_<run_id>.txt` + `run_<run_id>.json`，按 PID 采进程显存并同时记整卡与基线；三次成功运行一致 |
| P0-3 | 补丁非标准、来源未固定 | 上游 SHA 固定并在启动时校验；补丁重制为 `a/ b/` 标准格式；正/反向 `git apply --check` 双验证；配置改为模板渲染（仓库不含机器绝对路径） |
| P1-4 | 对比元数据自相矛盾 | `make_compare.py` 记录真实解码帧数、时长、源帧号与裁剪窗口；`prep_input.py` 动态测量（不再写死 4.7 s / 1.39×），自动建目录、校验视频 |
| P1-5 | 只有 slot15 | 补跑 slot13/14；每个 episode 独立输入目录/experiment_name/输出/日志；输入目录必须**恰好 1 个 mp4**（否则拒绝运行），派生媒体放 `viz/` |
| P1-6 | 报告生成器只认 batch_0、易覆盖 | 按 episode 收集、媒体唯一命名、页面显示真实完成数量；官方三拼与单独机器人视频并列；统计面板修正；未知布局**报错**而非静默统计 |
| P2-7 | `quality_gate.py` 左手分支写死 `valid_right` | 改为 `f"valid_{args.side}"` |

---

## 10. 复现命令

```bash
cd /scratch2/lijh/Human2Robot
# 0) 网络（服务器无外网时才需要；仅绑定 127.0.0.1）
ssh -N -R 7897:127.0.0.1:7897 lijh@<server> &
export HTTPS_PROXY=http://127.0.0.1:7897
# 1) 输入适配（自动建目录、校验、动态记录元数据）
.venv/bin/python scripts/mitty/prep_input.py \
  --video outputs/ego2robot/canonical/15_libero_object_task02_demo_34/video_L.mp4 \
  --out-dir outputs/mitty/rgb_only/slot15 \
  --name 15_libero_object_task02_demo_34 \
  --caption "pick up the salad dressing and place it in the basket"
# 2) 推理（校验 SHA/补丁，独立 run_id，产物可解码校验，退出码透传）
bash scripts/mitty/run_infer.sh slot15 checkpoints/mitty/Mitty_Model/epic_5B.ckpt slot15 1
# 3) 展示媒体 + 页面
bash scripts/mitty/make_media.sh slot15
.venv/bin/python scripts/mitty/build_report_html.py
```

---

## 11. 版本与校验记录

| 项 | 值 |
|---|---|
| Mitty 源码 | `e41e3784f819e39e05616040bc635426bddb0581`（2026-01-14） |
| 补丁 | `patches/0101-mitty-inference-bf16.patch`（2 行，仅 dtype；正/反向验证通过） |
| Mitty 权重 | `checkpoints/mitty/Mitty_Model/epic_5B.ckpt`，1 706 383 105 B |
| 基础模型 | `checkpoints/mitty/base_wan22_ti2v_5b/`，28 文件，31.85 GB（逐文件字节校验） |
| 环境 | py3.12.16 / torch 2.6.0+cu124 / diffusers 0.35.2 / peft 0.17.1 / transformers 4.48.1 |
| 运行记录 | `logs/mitty/run_<run_id>.json` + `logs/mitty/infer_<run_id>.log`（逐次） |
| 展示媒体 | `docs/phase3_report/media/`（20 个，3.6 MB） |
| HTML | `docs/phase3_report/index.html`（相对路径） |

---

## 12. 局限（冻结时的真实状态）

1. 机器人形态由模型生成，**不是指定机器人**，不能直接当 Panda 控制数据。
2. 结构变形与物体重绘是模型原生表现，未做生成后修补。
3. 没有真值机器人视频，**接触是否真实发生未评估**；观感不能证明物理抓取成功。
4. 未跑 14B（需另下 14B 基础模型，当前网络条件下不现实）。
5. 只用单张 A40；多卡并行未验证（显存不允许同卡共存两个进程）。
6. Prompt 未做搜索，直接使用数据集任务描述。
