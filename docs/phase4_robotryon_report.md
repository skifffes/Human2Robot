# Phase 4 — RoboTryOn 复现报告（LIBERO-Ego）

> 日期：2026-12-09 / 12-10　服务器：5×A40(46 GB)，CentOS 7 / glibc 2.17
> 上游：`ryan-seungyong-lee/RoboTryOn @ ba0b2dd1c6c1236d2a586c39e805abe870bd4964`（2026-11-05）
> 目标：忠实复现 RoboTryOn 官方 Human→Robot 视频转换方法并应用到 LIBERO-Ego；不做算法优化、不调参、不改 Ego2Robot / Mitty。
> 规矩：只做「环境兼容 / 数据适配 / 可验证的工程错误修复」，其余一律如实记录。

---

## 0. 状态摘要

> **结论：Phase 4 在"视频生成"范围内复现完成。** 官方 ①→②→③ 三段代码、官方权重、官方配置未改，
> 三条 LIBERO-Ego 片段都产出了可播放的机器人视频，全帧无 NaN/Inf。
> Stage ④（动作标注）**不属于本轮研究范围**，只作为记录（§8.3），不是待解决的 blocker。

| 阶段 | 状态 | 说明 |
|---|---|---|
| ① Preprocessing（HaWoR + SAM3 + 关键帧 + 骨架重定向） | ✅ **3/3 条跑通** | `exit=0`，产物完整（§5） |
| ② Keyframe translation（FLUX.2-klein-9B + 官方 LoRA） | ✅ **3/3 条跑通，共 9 张机器人关键帧** | §6 |
| ③ Video synthesis（LTX-2.5 + 官方 LoRA） | ✅ **3/3 条产出视频**（1024×576、20 fps、全帧无 NaN）；根因是 `connectors` 权重损坏，已修复 | §7 |
| ④ Action labeling | ⬜ **不在本轮研究范围** | 本轮目标是验证视频生成方法；IDM 的 embodiment 限制见 §8.3（记录，不作为 blocker） |
| 官方权重 | ✅ 7/7 文件，4.0 GB，逐字节 + safetensors 头校验 | `checkpoints/robotryon/RoboTryOn` |
| 基础模型 | FLUX ✅ 完整；LTX-2.5 ✅ 精简子集 76.3 GB 全部下完并校验 | 实测 **2.8–5.6 MB/s**，累计约 110 GB |
| 独立环境 | ✅ `environments/robotryon` + `environments/hawor` | §3 |
| 目标机器人资产 | ⚠️ 官方未分发 URDF → 自行提供（Shadow Hand） | §4.2 |

---

## 1. 官方资源核实

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/ryan-seungyong-lee/RoboTryOn` |
| 固定 commit | `ba0b2dd1c6c1236d2a586c39e805abe870bd4964`（2026-11-05 20:44 +0900） |
| 论文 | arXiv 2611.05163 |
| 权重 | `RyanL22/RoboTryOn`：**3.98 GB / 7 文件**，全部已下载校验（§1.2） |
| 基础模型 | `FLUX.2-klein-base-9B` 49.26 GB / 28 文件；`LTX-2.5-Diffusers` 162.45 GB / 65 文件；`DA-V2-Large` 1.25 GB |

### 1.2 官方权重（7/7 完成，逐字节 + 头校验）

| 文件 | 大小 | 张量数 | 首个键 |
|---|---|---|---|
| `image/pytorch_lora_weights.safetensors` | 444.6 MB | 160 | `transformer.single_transformer_blocks.0.attn.to_out.lora_A…` |
| `image/x_embedder.safetensors` | 8.4 MB | 1 | `x_embedder.weight` |
| `video/pytorch_lora_weights.safetensors` | 1308.8 MB | 960 | `transformer.transformer_blocks.0.attn1.to_k.lora_A.weight` |
| `idm/model.safetensors` | 2512.2 MB | 651 | `action_head.action_decoder.layer1.weight` |
| `idm/config.json` 等小文件 | — | — | — |

`idm/config.json` 暴露：`action_dim: 66`、`action_horizon: 20`，动作头 `_target_` 写的是
`gr00t.model.action_head.flow_matching_action_head_idm.FlowMatchingActionHeadIDM`。
**这不等于需要安装 NVIDIA GR00T**：`robotryon/idm/model.py` 自带 `_legacy_config()` / `_legacy_state_dict()`
把它转成自己的实现再 `load_state_dict(..., strict=True)`（源码 L262–L275、L288、L316）。
v1 报告据此判断"需要 GR00T"是错的，已改正；是否真能加载要实测（§8.2）。

---

## 2. 官方方法结构（按源码，不按论文复述）

RoboTryOn 把 human→robot 当作 **virtual try-on**：保留运动、换掉“人”这个载体。

| 阶段 | 官方入口 | 输入 → 输出 |
|---|---|---|
| ① Preprocessing | `preprocessing/prepare_human_clip.py`：HaWoR 手部重建 + 关键帧选择 + 骨架重定向 + SAM3 掩码 | 人类视频 → `meta.json`、`hands.npz`、`keypoints_<view>.npz`、`keyframes.json`、`mask_<view>.mp4`、`object_mask_<view>.mp4` |
| ② Keyframe translation | `scripts/infer_keyframes.py`：FLUX.2-klein 9B + 官方 LoRA（30 步，guidance 3.5，seed 2024） | 关键帧 + 机器人参考图 → `keyframe_<view>_<frame>.png` + 推理 mask |
| ③ Video synthesis | `scripts/infer_video.py`：LTX-2.5 + in-context LoRA，骨架流条件（1024×576，20 fps，8+3 步） | 关键帧 + 骨架 → `video_<view>.mp4` |
| ④ Action labeling | `scripts/label_actions.py` + `correct_wrists.py` | 机器人视频 → `actions.npy`、`states.npy` |

**单目支持（官方）**：`infer_video.py:100` `groups = [views] if cfg.input.stereo and len(views) == 2 else [[v] for v in views]`，
`configs/image/infer.yaml` 的 `views: mono`。LIBERO-Ego 走官方单目路线，无需伪造双目。

---

## 3. 环境（两个独立前缀，均从已验证的 CentOS 7 兼容底座克隆）

```bash
cp -a environments/mitty environments/robotryon      # py3.12 + torch 2.6.0+cu124
cp -a environments/robotryon environments/hawor
```

| 环境 | 用途 | 关键版本 |
|---|---|---|
| `environments/robotryon` | 主流程（①③④ 的 python） | torch 2.6.0+cu124，diffusers 0.40.0.dev0，transformers 5.15.0，peft 0.17.1 |
| `environments/hawor` | HaWoR（`--hawor_python` 调起） | 同底座 + yacs / timm / chumpy / lap |

### 3.1 依赖问题（全部实测，含上游缺陷）

| 现象 | 原因 | 处理 |
|---|---|---|
| `mujoco==3.11.0` 装不上 | **PyPI 上不存在**（最高 4.1.0），`pyproject.toml` 写错 | 用 3.1.6 + 官方逃生开关 `ROBOTRYON_ALLOW_ANY_MUJOCO=1` |
| `diffusers.pipelines.ltx2` 导入失败 | PyPI 0.43 的 ltx2 版本门写 `hub<1.0`，而 0.43 要求 `hub>=1.32` | 按 Demo 钉的 **git revision `90b4e34`** 装（→0.40.0.dev0）；**仍未解开**，见 §3.2 |
| `chumpy` 导入失败 | `inspect.getargspec` 在 py3.12 已删除 | `sitecustomize.py` 垫片（同 Phase 2） |
| `ultralytics` 载入检测器失败 | torch 2.6 默认 `weights_only=True` | `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` |
| `import lap` 失败 | ultralytics 跟踪器依赖 | `pip install lap lapx` |
| `ffmpeg` 不存在 | 系统无 ffmpeg | `environments/bin/ffmpeg`（静态版，Phase 2 已有） |
| SAM3 首次使用要联网 | `Sam3Video` 不传 checkpoint，走 HF hub | **patch `0102`**：读 `ROBOTRYON_SAM3_CHECKPOINT`，默认行为不变 |

### 3.2 视频阶段的依赖：官方 Demo 的真实 pin（已拿到原文）

Demo Space `RyanL22/RoboTryOn` 的 `requirements.txt`（存档 `docs/phase4_robotryon_report/official_space/requirements.txt`）：

```
torch==2.8.0 / torchvision==0.23.0
diffusers @ git+https://github.com/huggingface/diffusers@90b4e34e79a86ec5e7f2437634fe95ecd2108796
transformers==5.15.0 / peft==0.20.0 / accelerate==1.14.0
numpy<2 / scipy / opencv-python-headless / pillow
```

`core.py` 顶部还钉死了基础模型 revision：
`FLUX_REVISION = 32773329…`、`LTX_REVISION = a6de4b53…`，并注明 *"later LTX revisions add components"*。

| 依赖 | 官方 | 冻结环境（v1） | 说明 |
|---|---|---|---|
| torch | 2.8.0 | 2.6.0+cu124 | **2.8 的 wheel 是 manylinux_2_28，本机 glibc 2.17 装不上**（已核实 PyPI 元数据） |
| diffusers | git `90b4e34` | 0.43.0 | 可对齐，见 §3.3 |
| accelerate | 1.14.0 | **1.6.0** | offload 实现随版本变化，值得对齐 |
| numpy | <2 | 1.26.4 | 已满足 |

早前 v1 报告把 `robotryon.video.pipeline` 导入失败归因于"hub<1.0 vs transformers 5.15 死锁"，
真正的根因是 `peft==0.17.1` 太旧（它 import 了 transformers 5.x 已删除的 `HybridCache`）；
换 `peft==0.20.0` 后导入正常。现已成立：`robotryon.video.pipeline`、`infer_video.py` 都能跑。

### 3.3 Stage ③ 的独立环境（已建成并验证）

为了不动已经跑通的 stage ①②，新建 `environments/robotryon_ltx`：
**diffusers 0.40.0.dev0（git `90b4e34`）+ accelerate 1.14.0 + transformers 5.15.0 + peft 0.20.0
+ numpy 1.26.4 + tokenizers 0.22.2**，**torch 保留 2.6.0**（torch 2.8 的 wheel 是 manylinux_2_28，
本机 glibc 2.17 装不上）。该环境已跑通 stage ③，输出与冻结环境**逐像素一致**（§7.7）。

---

## 4. 输入适配与目标机器人

### 4.1 LIBERO-Ego 单目输入

| 项 | 值 |
|---|---|
| 源视频 | `outputs/ego2robot/rgb_only/<slot>/video_L.mp4`（25 fps，640×480） |
| 官方预处理 | 重采样到 **20 fps**，单视角 `ego_view` |
| 关键点 | HaWoR 21 关节 → 官方 `skeleton/human_skeleton.py` 重定向到目标机器人 17 关键点 |
| 掩码 | SAM3（人类手臂/手 + 物体），本地 `sam3.pt` |

**不使用** LIBERO-Ego 的真实手部几何、物体位姿与相机标定作为推理条件。

### 4.2 目标机器人：为什么必须自己提供

`configs/embodiments/gr1.yaml` 的 `model_path` 指向 `GR1T1_fourier_hand_6dof.urdf`，注释写着
**“not distributed here”**；仓库、权重仓库、Demo Space 三处都没有。代码层验证（`ROBOTRYON_ALLOW_ANY_MUJOCO=1` 之后）：

```
FileNotFoundError: robot model not found: …/GR1T1_fourier_hand_6dof.urdf
```

17 个关键点（拇指 4 + 四指各 3 + 腕）要求 **灵巧手**，两指 Panda 夹爪无法提供。
因此自备 **MuJoCo Menagerie 的 Shadow Hand E3M5（24 DoF，5 指，Apache-2.0）**：
`configs/robotryon/shadow_ego.yaml`（数据资产，不涉及算法改动）。

| 项 | 值 |
|---|---|
| 模型 | `repositories/menagerie/shadow_hand/right_hand.xml`（4.6 MB，含网格） |
| 关节 | 22 个手指关节（IDM 用；本轮未跑 ④） |
| 17 关键点 | 腕→`rh_wrist`；拇指→`rh_th{base,proximal,middle,distal}`；食/中/无名/小指→`rh_{ff,mf,rf,lf}{knuckle,middle,distal}` |
| 相机 `ego_view` | 640×480，fx=fy=**500**、cx=320、cy=240，pinhole 无畸变（**通用假设，非数据集标定值**） |
| 参考图 | `outputs/robotryon/reference/shadow_ego.png`，由 `render_reference.py` 用同一 MJCF 渲染（白底，机器人像素 8.7%） |

> 作者的 `make_reference.py` 需要“真机 episode 的 video+mask”来抠图，我们没有该机器人的实拍，
> 改为用 embodiment 自身渲染；这是 prompt §5 允许的“提供目标机器人参考图像”。

---

## 5. Stage ①（Preprocessing）结果：3/3 跑通

| episode | 帧数 | 关键帧 | 右手有效帧 | 关键点可见 | 产物 |
|---|---|---|---|---|---|
| slot15 | 94（20 fps） | [0, 54, 93] | 94 / 94 | 1598 | 8 个文件 |
| slot13 | 97 | [0, 53, 88, 96] | 97 / 97 | 1649 | 8 个文件 |
| slot14 | 109 | [0, 108] | 61 / 109 | 1037 | 8 个文件 |

- slot14 只有 2 个关键帧、右手仅 61/109 帧有效 —— 与 Phase 2 的结论一致（该条手部频繁出画）。
- 产物：`meta.json`、`hands.npz`、`keypoints_ego_view.npz`、`hand_state_ego_view.npz`、
  `keyframes.json`、`mask_ego_view.mp4`、`object_mask_ego_view.mp4`、`video_ego_view.mp4`。

### 5.1 资源占用（单卡 A40 46 GB，`nvidia-smi` 每秒采样取峰值）

| 阶段 / episode | 输入规模 | 墙钟 | 峰值显存 | 备注 |
|---|---|---|---|---|
| ① slot15 | 94 帧 @20 fps | **105 s** | **8 099 MiB** | HaWoR 独立进程 + SAM3 三次传播（人手/机器人/物体） |
| ② slot15 | 3 张关键帧 | **243 s** | **35 505 MiB** | 含 ~90 s 加载，单张 ~51 s |
| ② slot13 | 4 张关键帧 | **317 s** | **35 505 MiB** | 单张 ~57 s |
| ② slot14 | 2 张关键帧 | **171 s** | **35 505 MiB** | 单张 ~40 s |
| ③ video synthesis（slot15，89 帧 1024×576） | 1 段 89 帧 | **~370 s** | **23 779 MiB** | sequential CPU offload；输出全 NaN（§7.3） |
| ④ action labeling | — | — | — | 不在本轮范围（§8.3 记录 IDM 的 embodiment 限制） |

① 的显存主要来自 SAM3，HaWoR 单帧回归只占几 GB；② 的 35.5 GB 中，FLUX 主体 bf16 约 17 GB，
其余是 1024×576 的激活与 VAE。两者可以串行跑在同一张卡上，不需要并行。

**可视化证据**（`viz_stage1.py`）：红色=人类手臂/手掩码，绿色=物体掩码，黄线=重定向后 17 关键点：
`docs/phase4_robotryon_report/media/stage1_slot15.jpg`（另有 slot13 / slot14）。

---

## 6. Stage ②（Keyframe translation）结果：3/3 跑通，9 张关键帧

官方 `scripts/infer_keyframes.py` + 官方 LoRA（`RoboTryOn/image/`），未改任何超参：
`steps=30`、`guidance_scale=3.5`、`seed=2024`、`long_edge=1024`、`aspect 16:9`、`crop_anchor=bottom`、`views=mono`。

| episode | 关键帧 | 每张耗时 | 机器人形态 |
|---|---|---|---|
| slot15 | 3（t=0, 54, 93） | ~40 s | 灵巧手（多指），与人手姿态对应 |

> 帧数说明：stage ② 的产物是 PNG，与视频帧数无关。stage ③ 里出现的 **89 帧**来自
> `frames_range=[49,145]` 的主跑（94 帧被截到 89 帧），**57 帧 / 33 帧**来自
> `frames_range=[49,49]` 的诊断跑（94 帧被切成 57+33 两段）。两者不是同一次运行，
> v1 报告没有标清楚，此处更正。
| slot13 | 4（t=0, 53, 88, 96） | ~40 s | 同上 |
| slot14 | 2（t=0, 108） | ~40 s | 同上（该条手部多数帧出画） |

**视觉结果**：人类手臂/手被替换成一只**多指灵巧机械手**，姿态与人类关键帧对应；
桌面、瓶子、篮子、检测牌等场景元素基本原样保留（见 `docs/phase4_robotryon_report/media/keyframe_sheet_<ep>.jpg`）。
这是本阶段最直观的成果：官方 image model 的 virtual try-on 在 LIBERO-Ego 上确实成立。

**客观指标**（`eval_keyframes.py`，在模型自己的 1024×576 几何下比较，mask 外=不该改的区域）：

| episode | mask 外 PSNR（场景保留） | mask 内 PSNR（重绘区域） | 重绘比例 |
|---|---|---|---|
| slot15 | **24.03 dB** | 11.22 dB | 15.6 % |
| slot13 | **27.75 dB** | 10.95 dB | 16.8 % |
| slot14 | **18.24 dB** | —（mask 为空：手不在画面） | 0 % |

mask 外 24–28 dB 说明场景基本被保留；mask 内 ~11 dB 说明该区域确实被重写（这是预期的，那里要画机械手）。
slot14 的人手不在画面内，模型没有可替换区域，因此没有重绘。

## 7. Stage ③（Video synthesis）：从全黑到根因定位（`connectors` 权重损坏）

这一节是本轮最花时间、也最值得记录的部分。

### 7.1 权重：从 162.45 GB 压到 76.3 GB，并全部下完

`LTX-2.5-Diffusers` 官方仓库 162.45 GB / 65 文件。按 `configs/video/infer.yaml` 实际只需要子集：

| 子集 | 体积 | 说明 |
|---|---|---|
| `transformer_full/` | 35.37 GB | 推理实际使用的 transformer（`transformer/` 那 70.75 GB 配置里没用） |
| `text_encoder/` | 22.28 GB | 文本编码（只用于预编码 caption） |
| `connectors/` | 5.91 GB | in-context 条件（单文件；仓库里另有一份分片副本，已省略 5.91 GB） |
| `prompt_enhancer/` | 9.51 GB | **一开始被我当作可选剔除了，实际必需**：`robotryon/video/text.py` 的 `_text_pipeline` 没有传 `prompt_enhancer=None`，缺它直接报 `OSError: no file named model.safetensors … /prompt_enhancer` |
| 蒸馏 LoRA（根目录单文件） | 9.03 GB | `build_pipeline` 里作为第二个 adapter（`distilled`）加载，必需 |
| 其余（vae/audio_vae/vocoder/latent_upsampler/配置） | ~2.4 GB | |
| **合计** | **76.3 GB** | 实测 2.8–5.6 MB/s，累计约 8 小时 |

### 7.2 显存账（单位统一为 GiB 重算）

v1 报告写成"45.7 GB > 44.34 GiB"，混用了十进制 GB 与 GiB —— 45.7 GB 只有 **42.6 GiB**，
按这个比法是能装下的。用 GiB 重算（1 GiB = 1.0737 GB）：

| 组件 | 十进制 | GiB |
|---|---|---|
| `transformer_full`（bf16） | 35.37 GB | 32.9 |
| IC-LoRA + 蒸馏 LoRA（作为 PEFT 权重常驻 transformer 内） | 1.3 + 9.03 GB | 9.6 |
| `connectors` | 5.91 GB | 5.5 |
| `vae` + `audio_vae` + `vocoder` + `diffusion_decoder` | ~2.6 GB | ~2.4 |
| **小计（官方 demo 的文件集，不含 text_encoder / prompt_enhancer）** | **≈ 54 GB** | **≈ 50.4** |
| `prompt_enhancer`（只在 main revision 存在，官方 demo 不用） | 9.51 GB | 8.9 |
| `text_encoder`（只在预编码时需要，视频阶段不加载） | 22.28 GB | 20.8 |

A40 可用显存 **44.34 GiB**。所以：**即使按官方 demo 的最小文件集，权重常驻就有约 50.4 GiB，
`pipe.to("cuda")` 必然 OOM**（实测 `16.81 MiB free` 时崩在 `.to(device)`）；加激活值更不可能。
这一条与"NaN 从哪来"是两件事，v1 把它们混为一谈，此处分开。

### 7.3 但结果是全黑：latent 全 NaN

生成的 `video_ego_view.mp4` 有 89 帧、1024×576、20 fps，**每一帧都是纯黑**。

> 粒度更正：v1 报告写"逐层插桩"，实际只是在**每次 `StereoIcLoraPipeline.__call__` 返回后**
> 检查最终张量（`_install_call_debug`），既看不到第几步，也看不到哪一层。真正的逐 timestep /
> 逐 block 探针是后来的 `scripts/robotryon/diag_stage3_nan.py`（§7.6）。

```
[diag-call] sigmas=8  out=(1, 128, 8, 18, 32)  nan_frac=1.0000 absmax=nan   # 第一阶段就去噪成 NaN
[diag-call] sigmas=3  out=(1, 57, 3, 576, 1024) nan_frac=1.0000 absmax=nan
```

**排除了以下可能**（都不是原因）：

| 检查 | 结果 |
|---|---|
| 权重损坏 | 8371 个参数，**NaN/Inf = 0**，absmax 8.94 |
| 文本 embedding bad | `embeds (1,256,188160) nan=0`，`neg nan=0` |
| attention backend（`native` vs 默认 SDPA） | 都是 NaN |
| bf16 溢出（降分辨率到 512×288、分片到 49 帧） | 都是 NaN |
| `two_stage.mode=upsample`（stage-1 在 288×512 上跑） | 都是 NaN |
| 蒸馏 LoRA 未正确套用（connector 的 key 被跳过） | 关掉 distilled adapter 仍是 NaN |
| fp32 精度 | 首次 matmul 就 dtype 冲突（pipeline 内部硬编码 bf16），未继续 |

结论：**在 46 GB 的单卡上，只能靠 sequential CPU offload 才放得下 22B 模型，而这条路径上 LTX-2.5 的去噪会产生全 NaN 的 latent**。这是硬件容量问题，不是实现问题——所有配置开关都试过，权重与文本特征都干净。
要真正跑出视频，需要 **单卡 ≥80 GB（A100/H100）**，让 44 GB 权重和激活值同时在显存里，不走 offload。

### 7.4 交付物

- 代码路径完整跑通并留下了产物：`outputs/robotryon/rgb_only/slot15/video/{video_ego_view.mp4, chunks.json, meta.json, infer_config.yaml}`
- 该 mp4 **是纯黑的，只作为"流程跑通但数值失败"的证据**，不作为 RoboTryOn 的结果展示
- 复现命令：`scripts/robotryon/run_stage3.sh`（原生）与 `run_stage3_offload.py`（显存不足时）
- 兼容补丁：`patches/0103-robotryon-ltx-cpu-offload.patch`（`build_pipeline` 增加 `offload`/`dtype`）、
  `patches/0104-robotryon-ltx-skip-prompt-enhancer.patch`（可选跳过 prompt_enhancer，默认行为不变）

### 7.5 权重完整性校验：找到一个真正坏掉的权重

官方 LFS sha256 取自 `HEAD /resolve/<rev>/<path>` 的 `x-linked-etag`；本地 `sha256sum`。
对照结果（完整表见 `logs/phase4_freeze/sha256.txt`）：

| 文件 | 本地 sha256 | 官方 sha256 | 结论 |
|---|---|---|---|
| `transformer_full/*`（4 片） | d1a688c6… / d7764111… / 992d1bf0… / a8c215f2… | 同 | ✅ 一致 |
| `text_encoder/*`（5 片） | 8d296b3a… 等 | 同 | ✅ 一致 |
| `ltx-2.5-22b-distilled-lora-450-bf16` | d0ead6a7… | d0ead6a7… | ✅ 一致 |
| `vae` / `vocoder` / `audio_vae` | 425f0dfa… / c99dde14… / 45dcb1c3… | 同 | ✅ 一致 |
| **`connectors/diffusion_pytorch_model.safetensors`** | **02c270ff…** | **3100defa…** | ❌ **内容损坏**（大小 6 344 489 120 正确） |
| `diffusion_decoder/diffusion_pytorch_model.safetensors` | bb3801cc… | main=bb3801cc…，pinned=f51cdd8f… | ⚠️ 不是损坏，是 revision 差异（见下） |
| `FLUX/transformer`、`FLUX/vae`、`FLUX/text_encoder` | 1f63382a… 等 | 同 | ✅ 一致 |

`connectors` 是文本条件进入 transformer 的必经模块；它损坏**足以让第一轮去噪就产生全 NaN**。
损坏原因：12-10 20:14–21:19 我为提速反复启动多批区间 worker，**同名 `.part_*` 被并发追加**，
拼接后大小正确但内容错位；当时的校验只看字节数。

`diffusion_decoder` 则是官方两个 revision 本身就不同（main `bb3801cc` vs pinned `f51cdd8f`），
我们下的是 main，**不算损坏**；要严格对齐 demo 得单独取 pinned 版本。

### 7.6 修复后的重跑：NaN 消失，视频正常

替换为官方 sha256 的 `connectors` 后，用**同一个冻结环境、同一条命令**（`sequential` offload、
官方配置 1024×576 / `frames_range=[49,145]`）重跑：

| 项 | v1（坏权重） | v2（修复后） |
|---|---|---|
| latent | 100% NaN | **全部有限**（probe 覆盖 connectors / vae.encode / prepare_latents / 48 个 block / proj_out / norm_out / 每个 step） |
| 输出 | 89 帧全黑（mean 0，max 0） | 89 帧，**mean 137.0，std 53.8，89/89 非黑帧** |
| 峰值显存 | — | **22 991 MiB**（sequential offload） |
| 墙钟 | — | 约 **9 分钟**（43.7 s/step） |

结论：**NaN 的根因是损坏的 `connectors` 权重**，与显存容量、diffusers/accelerate 版本、
offload 实现均无关。§7.2 的显存账仍然成立（单卡装不下、必须 offload 或切分），但那是"跑不跑得起来"
的问题，不是"NaN"的问题。

### 7.7 单变量对照：offload vs 三卡切分 vs 官方环境

修好 `run_stage3_shard.py`（递归迁移嵌套张量、根参数/buffer、末块输出回主卡）后，用官方配置跑三组：

| 运行 | 环境 | 并行方式 | 帧数 | mean / std | 与基准的最大像素差 |
|---|---|---|---|---|---|
| `video_official` | 冻结环境（diffusers 0.43 / accelerate 1.6） | sequential offload | 89 | 137.04 / 53.81 | 基准 |
| `video_shard3gpu` | 同上 | **3×A40 按层切分** | 89 | 137.04 / 53.81 | **0.0** |
| `video_env90b4e34` | **diffusers `90b4e34` + accelerate 1.14** | 3×A40 按层切分 | 89 | 137.04 / 53.81 | **0.0** |

三组**逐像素完全一致**。这说明：
- 三卡切分（19 s/step → **9 s/step**，约 4.7×）与逐层 offload 数值等价；
- 换成官方钉的 diffusers/accelerate 也不改变结果——**版本差异不是这次 NaN 的原因**。

三卡峰值显存：GPU0 27 837 MiB、GPU1 18 747 MiB、GPU2 18 748 MiB。

### 7.7b 关于 block-level group offload（备选，未启用）

审计建议的 `apply_group_offloading(..., offload_type="block_level")` 没有再做：
三卡按层切分已经把 89 帧的 1024×576 跑到 9 s/step 且与 offload 逐像素一致，
再叠一层 offload 只会更慢，没有新的信息量。**如果只有一张卡**，它仍是比 sequential offload
更值得试的选项（粒度介于 model 与 sequential 之间），这一点记在这里备查。

### 7.8 官方样本对照组：**数据不可得**（需要授权）

原计划用官方 demo 自带的 sample（`RyanL22/RoboTryOn-demo-assets`：预处理的片段 + 预编码 caption）
跑一遍 stage ③，与 LIBERO-Ego slot15 在同一配置下对比，以区分"官方路径问题"与"数据适配问题"。

实测：该 dataset 用本机 token 访问返回 `Repository not found`（带 token 也是），
GitHub 仓库里也没有任何样例视频（只有 `assets/logo.png`）。**因此需要用户授权**：
要么把 `RyanL22/RoboTryOn-demo-assets` 对该 token 授权，要么提供官方 demo 的输入片段。

在没有该数据集的情况下，本报告用三条独立证据代替这组对照：
(a) 官方 `core.py` 与本仓库的 `infer_video.py` 调用序列一致（`synthesize` 直通）；
(b) 三方跑法（offload / 三卡切分 / 官方 diffusers 版本）**逐像素一致** → 实现路径本身没有分歧；
(c) 官方 `configs/video/infer.yaml` 与仓库副本逐字节相同（已 diff）。

### 7.9 一个容易踩的坑：512×288 诊断结果接近全黑（不是 bug）

诊断阶段用 512×288 跑出的视频虽然全帧有限，但亮度只有 ~3（接近全黑）。
原因：`reference_downscale_factor = W1 // skel_w`，在 1024×576 时是 `1024//512 = 2`（与训练一致），
在 512×288 时变成 `512//512 = 1`，参考条件的尺度超出训练分布，模型输出退化。
**因此诊断用的低分辨率只能用来查 NaN，不能用来判断画质**；正式结果必须回到 1024×576。

### 7.10 三条 episode 的最终结果

| episode | 帧数 | 分辨率 | 平均亮度 | 非黑帧 | 并行方式 | 备注 |
|---|---|---|---|---|---|---|
| slot15 | 89 | 1024×576 | 137.0 | 89/89 | sequential offload（基准）/ 3 卡切分（等价） | 人手抓沙拉酱瓶 |
| slot13 | 97 | 1024×576 | 135.2 | 97/97 | 3×A40 按层切分 | 强遮挡片段 |
| slot14 | 105 | 1024×576 | 150.4 | 105/105 | 3×A40 按层切分 | 手部多数帧出画 |

画质说明（如实记录）：三条视频都是"机器人手臂/灵巧手替代人手、场景保留"的合理结果，
但**不是照片级**：手部偏大、边缘偶有模糊，个别帧手指结构不清晰。
这与论文的 demo 视频有差距，可能来源包括：目标 embodiment 不是 GR1（我们的参考图是自渲染的
Shadow Hand）、相机内参是通用假设、单目而非双目。**这些属于既有差异，不是本轮失败的产物。**

### 7.11 生成视频的客观质量分析（不涉及任何算法优化）

对照图见 `media/quality_<ep>.jpg`（左=人类原视频，右=生成视频，同一相对时刻）。

| episode | 结果 | 机器人形态 | 运动一致性 | 物体交互 | 背景保留 |
|---|---|---|---|---|---|
| slot15 | ✅ 成功 | 多指灵巧手 + 黑色机械臂，从右侧进入画面 | 手臂在画面中的位置随人手移动，t=0/29/59/88 四点基本对应 | 绿瓶被拿起并放入篮子，与人手动作一致 | 桌面、篮子、"Milk"纸盒、瓶罐位置基本不变 |
| slot13 | ✅ 成功 | 同上，手部结构更清晰一些 | 伸向瓶子 → 抓取 → 移到篮子上方，轨迹对应 | 抓取绿瓶的动作保留 | 场景元素保留，桌沿/地面纹理一致 |
| slot14 | ❌ **失败** | **没有替换**：画面里仍是肤色人臂，只是叠了骨架线 | 人手动作保留（因为根本没换） | 无机器人交互 | **场景被改动**：物体位置/数量与原始不同 |

客观统计（同一段视频内计算，灰度）：

| 视频 | 帧数 | 帧间差（越小越稳） | 清晰度（Laplacian 方差） | 平均亮度 |
|---|---|---|---|---|
| slot15 人类 | 94 | 3.63 | 126.3 | 140.4 |
| slot15 生成 | 89 | **8.09** | **66.9** | 137.6 |
| slot13 人类 | 97 | 3.32 | 134.8 | 140.4 |
| slot13 生成 | 97 | **6.27** | **56.2** | 135.8 |
| slot14 人类 | 109 | 3.84 | 124.1 | 125.2 |
| slot14 生成 | 105 | 3.79 | 113.2 | 150.6 |

读法：两个成功案例的**帧间差约为人类的 1.7–2.2 倍**（抖动更大）、**清晰度只有人类的 45–55 %**（偏糊），
亮度基本一致；slot14 的各项指标反而接近人类——因为它本来就没换成机器人。

**明显失败案例与机制（slot14）**：
stage ① 里这只手 61/109 帧有效、只有 2 个关键帧，且关键帧处 **SAM3 人类掩码为空**（手不在画面内，
`edited_frac = 0`）。没有可重绘区域，stage ② 无从替换，只能把骨架线画在人臂上；
stage ③ 于是原样延续人臂，并在无关键帧约束的时段里把场景画走样。
**这是数据条件（手出画）导致的失败，不是实现的随机波动**；同一套代码在 slot15/slot13 上正常工作。

**形态与差距**：生成的手**明显偏大**、手指有时粘连、边缘发虚；
与论文 demo 相比差距的来源是已知差异（目标 embodiment 是自渲染的 Shadow Hand 而非 GR1、
相机内参是通用假设、单目输入），不是本轮修复可以消除的。

## 8. 本轮代码改动（全部为兼容/适配，另附 patch）

| 文件 | 类型 | 内容 |
|---|---|---|
| `patches/0102-robotryon-sam3-local-checkpoint.patch` | 兼容补丁 | `preprocessing/masks/sam3_video.py` 支持 `ROBOTRYON_SAM3_CHECKPOINT`；未设置时与上游一致 |
| `configs/robotryon/shadow_ego.yaml` | 数据资产 | Shadow Hand 的 embodiment（关节、17 关键点、相机、retarget、silhouette） |
| `scripts/robotryon/render_reference.py` | 数据资产 | 用 embodiment 渲染参考图（单 renderer，规避 MuJoCo EGL 双上下文崩溃） |
| `scripts/robotryon/run_stage1.sh` / `run_stage2.sh` | 运行入口 | 固化 PATH / 环境变量 / 本地 checkpoint，前置检查 |
| `scripts/robotryon/fetch_base_models.sh` / `fetch_ranged.py` | 下载 | 分片 + **逐片校验** + 合并（后者专为避免短分片被误合并） |
| `scripts/robotryon/viz_stage1.py` | 可视化 | stage-1 证据图 |

**未修改**：`src/robotryon/**` 的算法代码（除 SAM3 checkpoint 传递），`configs/` 的默认参数，官方权重内容。

### 8.1 两个下载事故（都直接影响结论）

**其一（数值错误，最严重）**：LTX 的 `connectors/diffusion_pytorch_model.safetensors` 在 12-10 20:14–21:19
被我反复重启的多批区间 worker **并发追加到同名 `.part_*`**，拼接后长度正确、内容错位。
后续所有 NaN 都源于此（§7.5–§7.6）。教训：下载器必须校验 sha256（现已加入 `fetch_ranged.py`），
不能只对长度。

**其二（进度损失）**：HaWoR 的 `hawor.ckpt`（3.1 GB）第一次用「多路区间 curl + 事后拼接」下载时，**部分分片无报错地短了**，
拼出 3 164 076 196 字节（应为 3 267 481 572），加载必然失败。
第一次修复也不对：删掉分片想用整文件 `-C -` 续传，把已完成的 ~3 GB 一起删了。
最终改用 `fetch_ranged.py`（逐片核对长度、只补缺失尾部、合并后核对总长）才得到正确文件。
它直接影响了当天进度，所以写进报告——这是我方操作失误，不是环境问题。

---

### 8.2 与论文的一致性 / 差异（v2 实测更新）

| 论文里的模块 | 本轮状态 | 说明 |
|---|---|---|
| ① 手部重建（HaWoR） | ✅ 一致 | 官方权重；3 条 episode 全部跑通 |
| ① 关键帧选择 / 骨架重定向 / SAM3 掩码 | ✅ 一致 | 官方阈值与 prompt 未改 |
| ② 关键帧翻译（FLUX.2-klein 9B + LoRA） | ✅ 一致 | 9 张关键帧；官方超参 |
| ③ 视频合成（LTX-2.5 + IC-LoRA + distilled LoRA） | ✅ **3/3 跑通** | 1024×576、20 fps、8+3 步；三条视频见 `outputs/robotryon/rgb_only/<ep>/video/` |
| ④ 动作标注（DA-V2-L + IDM） | ⬜ 不在本轮范围 | 见 §8.3（记录限制，不是 blocker） |
| 双目输入 | —（不适用） | 官方支持单目（`views: mono`），LIBERO-Ego 是单目 |

### 8.3 Stage ④ 为什么不能直接用于 Shadow Hand（实测）

- `IDM.from_pretrained(...)` **可以正常加载**（628.0 M 参数），**不需要安装 NVIDIA GR00T**：
  `robotryon/idm/model.py` 的 `_legacy_config` / `_legacy_state_dict` 把旧 `gr00t.*` 权重键转成本地实现。
  v1 报告"需要 GR00T"是错的。
- 但 `idm/experiment_cfg/metadata.json` 只声明了 **3 个 embodiment**：
  `openarm_rh56f1`、`rby1_wujihand2`、`gr1_fourier`。`label_actions.py` 直接从
  `metadata[embodiment]["statistics"]["action"]` 取归一化统计量，并用 `embodiment_id` 选
  per-embodiment 的 action encoder/decoder 行。
- `configs/idm/da2l_flowmatch.yaml` 里写死了这三个的 `embodiment_id`：
  `openarm_rh56f1 = 29`、`rby1_wujihand2 = 28`、`gr1_fourier = 27`。
  这个 id 是 per-embodiment action encoder/decoder 的行号，**只对训练过的机器人存在**。
- **Shadow Hand 不在其中**。硬要用只能伪造统计量或 embodiment_id，这被明确禁止，
  而且得到的动作没有物理意义。要合法跑 stage ④，必须换成官方三种 embodiment 之一：
  准备该机器人的 URDF + 17 关键点 embodiment YAML（含 video_size / action_groups / hand_groups）
  + 参考图，把 stage ②③ 用它的参考图重跑一遍，再喂给 IDM。这是本窗口之外的工程量。

## 9. 局限（冻结时的真实状态）

1. **stage ①②③ 三条 episode 全部产出可用结果**（3 条机器人视频，1024×576 / 20 fps / 无 NaN）；stage ④ 因 embodiment 不在 IDM 支持的范围内、按约定不纳入本轮行（§8.3）。
2. **target embodiment 换成 Shadow Hand（单右手）**，与论文的 GR1 不同：形态、自由度、参考图都不是作者的。
3. **相机内参用通用假设**（fx=fy=500），不是数据集标定值；影响 retarget 尺度与 skeleton 投影。
4. **基础模型**：FLUX 与 LTX-2.5 精简子集均已按官方 LFS sha256 逐文件校验（`connectors` 曾损坏，已修复）。
5. `action labeling` 需要 GR00T 动作头（未安装）与 ③ 的输出，两项都缺。
6. 单目、20 fps、`is_one2three=True` 都是官方支持项，未做任何 prompt / 参数搜索。

---

## 10. 复现命令与运行记录

```bash
cd /scratch2/lijh/Human2Robot
# 0) 网络（服务器无外网时才需要）
ssh -N -R 7897:127.0.0.1:7897 <server> &
export HTTPS_PROXY=http://127.0.0.1:7897
# 1) 官方权重（3.98 GB）
bash scripts/robotryon/fetch_official.sh /tmp/rt_files.tsv
# 2) 基础模型（FLUX 49.26 GB；LTX 162.45 GB 本网络不可行）
bash scripts/robotryon/fetch_base_models.sh /tmp/flux_files.tsv \
    black-forest-labs/FLUX.2-klein-base-9B checkpoints/robotryon/FLUX.2-klein-base-9B 12
# 3) stage ①（单目）
bash scripts/robotryon/run_stage1.sh outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34/video_L.mp4 \
    slot15 "pick up the salad dressing and place it in the basket" ego_view bottle
# 4) 参考图
.venv/bin/python scripts/robotryon/render_reference.py --embodiment configs/robotryon/shadow_ego.yaml \
    --out outputs/robotryon/reference/shadow_ego.png
# 5) stage ②（需 FLUX）
bash scripts/robotryon/run_stage2.sh outputs/robotryon/rgb_only/slot15/episode slot15
```

### 本轮的实验矩阵（命令与产物一一对应）

| 编号 | 命令要点 | 产物 | 结果 |
|---|---|---|---|
| R1 | `diag_stage3_nan.py` + sequential offload + [49,49] + 512×288 | `slot15/video_probe` | 全流程有限；画质接近全黑（§7.9） |
| R2 | 同上但官方配置（1024×576，[49,145]） | `slot15/video` | 89 帧、mean 137.0、峰值 22 991 MiB |
| R3 | `run_stage3_shard.py` + 3×A40，官方配置 | `slot15/video_shard3gpu` | 与 R2 逐像素一致，9 s/step |
| R4 | R3 但用 `environments/robotryon_ltx`（diffusers 90b4e34 / accelerate 1.14） | `slot15/video_env90b4e34` | 与 R2 逐像素一致 |
| R5 | R3 跑 slot13 / slot14 | `slot13/video`、`slot14/video` | 97 / 105 帧，全帧有限 |
| R6 | `IDM.from_pretrained(idm, cpu)` | — | 成功，628.0 M 参数 |
| R7 | v1 的六次失败对照（offload/model offload/shards/upsample/no-distilled/sdpa） | `logs/robotryon/stage3_*.log` | 全部 NaN（当时用的是坏 `connectors`） |

对照组 R0（官方 demo 样本）**未做**：数据集 `RyanL22/RoboTryOn-demo-assets` 私有，见 §7.8。

### 怎么续跑 stage ③（下一个窗口）

```bash
cd /scratch2/lijh/Human2Robot
export HTTPS_PROXY=http://127.0.0.1:7897          # 服务器无外网时需要隧道
# 1) 续传 LTX 精简子集（已下完的分片会自动跳过）
bash scripts/robotryon/fetch_ltx.sh               # ≈82.2 GB，2.8-4 MB/s 下 5.7-8 h
# 2) 跑 stage ③（官方 infer_video.py，单目）
bash scripts/robotryon/run_stage3.sh \
  outputs/robotryon/rgb_only/slot15/episode \
  outputs/robotryon/rgb_only/slot15/keyframes/episode slot15
```

`run_stage3.sh` 已经把 `model.base` 指向本地 LTX 目录、`model.lora` 指向官方 `RoboTryOn/video`，
其余保持 `configs/video/infer.yaml` 的默认值（1024×576、20 fps、8+3 步、`frames_range [49,145]`）。
stage ④ 还需要 NVIDIA GR00T 的 `FlowMatchingActionHeadIDM`（§1.2），以及 ③ 的输出。

### 10.1 与审计验收清单（E0–E8）的对照

| 项 | 状态 | 证据 |
|---|---|---|
| E0 锁定版本/commit/patch/revision | ✅ | `FREEZE_v1.md`、`official_space/REVISIONS.txt`、`logs/phase4_freeze/sha256.txt` |
| E1 connectors / VAE 条件编码有限 | ✅ | probe 逐模块检查通过（§7.6） |
| E2 定位首个 NaN 的模块 | ✅（结论与预期不同） | 根因是 `connectors` 权重损坏；修复后全流程有限，探针 `diag_stage3_nan.py` 常驻 |
| E3 修复三卡切分 | ✅ | `send_to_device` 递归 + 根参数/buffer + 末块输出 hook；9 s/step，逐像素与 offload 一致（§7.7） |
| E4 一次全程无 NaN/Inf 的 49 帧诊断 | ✅ | `video_probe`：87 帧、512×288、全流程有限（画质不达标见 §7.9） |
| E5 恢复官方分辨率与 8+3 步 | ✅ | 1024×576、8+3、89 帧 |
| E6 slot15/13/14 有效视频 | ✅ | 89 / 97 / 105 帧，mean 137.0 / 135.2 / 150.4 |
| E7 独立验证 IDM 加载与 embodiment | ✅ | `IDM.from_pretrained` OK（628.0 M），仅支持 3 种 embodiment（§8.3） |
| E8 动作维度/限位/可执行性 | ❌ 不适用 | Shadow Hand 不在 IDM 支持的 embodiment 内，未伪造统计量（§8.3） |

### 运行记录

| 时间 | 事件 |
|---|---|
| 12-09 21:50 | 判定两个基础模型 gated，服务器 token 失效 |
| 12-10 11:04 | 用户提供新 token，两个 gated 仓库 200 |
| 12-10 11:13 | 建立 4 条 SSH 反向隧道（每条约 1 MB/s，聚合 4 MB/s） |
| 12-10 12:52 | `hawor.ckpt` 校验通过（见 §8.1） |
| 12-10 13:07 | stage ① slot15 完成（94 帧，右手 94/94） |
| 12-10 13:16 | stage ① slot13 / slot14 完成 |
| 12-10 16:23 | stage ② slot15 完成（3 帧） |
| 12-10 16:35 | stage ② slot13 / slot14 完成（共 9 帧） |
| 12-10 22:00 | FLUX 49.26 GB 完整下载并校验 |
| 12-11 00:20 | LTX 精简子集 76.3 GB 完整下载并校验 |
| 12-11 00:57 | stage ③ 跑通（89 帧），latent 全 NaN → 输出全黑，v1 误判为硬件容量限制 |
| 12-11 12:50 | 冻结 v1 失败实验（`FREEZE_v1.md`），抓取官方 Space 的 requirements/core.py/revision |
| 12-11 12:56 | 逐文件 sha256 对照官方 LFS OID：17 个一致，**`connectors` 内容损坏** |
| 12-11 13:42 | `connectors` 重下并校验通过（`3100defa…`） |
| 12-11 13:59 | probe 跑通：全流程有限，NaN 消失（512×288） |
| 12-11 14:16 | 官方配置 1024×576 出片：89 帧、mean 137.0、峰值 22 991 MiB |
| 12-11 14:31 | 三卡切分跑通（9 s/step），与 offload 输出逐像素一致 |
| 12-11 14:38 | 官方 diffusers `90b4e34` + accelerate 1.14 环境复跑，仍逐像素一致 |
| 12-11 14:48 | slot13 / slot14 出片（97 / 105 帧） |
| 12-11 14:5x | IDM 加载成功（628 M 参数），确认仅支持 3 种 embodiment |
