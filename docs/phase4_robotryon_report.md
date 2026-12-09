# Phase 4 — RoboTryOn 复现报告（LIBERO-Ego）

> 日期：2026-12-09　服务器：5×A40(46 GB)，CentOS 7 / glibc 2.17
> 上游：`ryan-seungyong-lee/RoboTryOn @ ba0b2dd1c6c1236d2a586c39e805abe870bd4964`（2026-11-05）
> 目标：忠实复现 RoboTryOn 官方 Human→Robot 视频转换方法并应用到 LIBERO-Ego；不优化、不调参、不改已有 Ego2Robot/Mitty 实验。
> **本轮结论先说**：官方源码与配置已核实并落地、官方权重已下载校验、独立环境已建好、包可安装；
> **但完整推理未能在本窗口内完成**，阻塞点是基础模型体积（**211.71 GB**）与官方未分发的机器人 URDF，详见 §5。

---

## 0. 状态摘要

| 项 | 状态 | 证据 |
|---|---|---|
| 官方源码 | ✅ 已 checkout `ba0b2dd` | `repositories/robotryon` |
| 官方权重 | ✅ **7/7 文件完成**，4.0 GB，逐字节 + safetensors 头校验 | `checkpoints/robotryon/RoboTryOn` |
| 独立环境 | ✅ `environments/robotryon/`（py3.12 + torch 2.6 + diffusers 0.40.0.dev0 + transformers 5.15） | §4 |
| 包安装 | ✅ `pip install -e ".[gen]"`，`import robotryon` 通过 | §4 |
| 官方配置 | ✅ `configs/pipeline.yaml` 可解析，四阶段参数已记录 | §3 |
| 基础模型 | ❌ 未下载（FLUX.2-klein 49.26 GB + LTX-2.5 162.45 GB） | §5 |
| 目标机器人资产 | ❌ 官方未分发 URDF | §5 |
| 端到端推理 | ❌ 未执行 | §5 |
| 生成视频 | ❌ 无（不伪造） | — |

---

## 1. 官方资源核实

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/ryan-seungyong-lee/RoboTryOn`，17.8 MB |
| 固定 commit | `ba0b2dd1c6c1236d2a586c39e805abe870bd4964`（2026-11-05 20:44 +0900） |
| 论文 | arXiv 2611.05163 —— *RoboTryOn: Synthesizing Dexterous Robot Demonstrations from Human Videos via Virtual Try-On*（KAIST / RLWRLD / Korea Univ.） |
| 权重仓库 | `RyanL22/RoboTryOn`，**3.98 GB / 7 个文件** |

### 1.1 权重文件（HF API 核实；大文件在本窗口内未下完，见 §5.1）

| 文件 | 字节数 |
|---|---|
| `idm/model.safetensors` | 2 512 228 128 |
| `video/pytorch_lora_weights.safetensors` | 1 308 752 560 |
| `image/pytorch_lora_weights.safetensors` | 444 621 672 |
| `image/x_embedder.safetensors` | 8 388 704 |
| `idm/experiment_cfg/metadata.json` | 96 805 |
| `idm/config.json` | 2 614 |
| `README.md` | 1 438 |

**完成情况：7/7 全部完成**（4.0 GB）。除了逐字节比对大小，还用 `safetensors.safe_open` 读头验证了内容：

| 文件 | 张量数 | 首个键 |
|---|---|---|
| `image/pytorch_lora_weights.safetensors` | 160 | `transformer.single_transformer_blocks.0.attn.to_out.lora_A…`（FLUX.2 单流块） |
| `image/x_embedder.safetensors` | 1 | `x_embedder.weight` |
| `video/pytorch_lora_weights.safetensors` | 960 | `transformer.transformer_blocks.0.attn1.to_k.lora_A.weight`（LTX transformer） |
| `idm/model.safetensors` | 651 | `action_head.action_decoder.layer1.weight` |

`idm/config.json` 还暴露了 IDM 的真实形状与来源：
`action_dim: 66`、`action_horizon: 20`，动作头的 `_target_` 是
**`gr00t.model.action_head.flow_matching_action_head_idm.FlowMatchingActionHeadIDM`** ——
即 IDM 依赖 NVIDIA **GR00T** 的动作头实现，而 `pyproject.toml` 里没有声明这个依赖。
这是第四个需要额外获取的外部件（§5 表里未列，单独在此记录）。
`scripts/robotryon/fetch_official.sh` 可续传（`curl -C -` / 分片 range）。

> 这三个 `.safetensors` **不是完整模型**，而是三阶段各自的适配器：
> 图像阶段是 FLUX.2-klein 的 LoRA、视频阶段是 LTX-2.5 的 in-context LoRA、IDM 是 Depth-Anything-V2-L 之上的 flow-matching 动作头。

### 1.2 基础模型（官方 README 指定，实测体积）

| 模型 | 体积 | 用途 |
|---|---|---|
| `black-forest-labs/FLUX.2-klein-base-9B` | **49.26 GB**（34 文件） | 关键帧翻译 |
| `Lightricks/LTX-2.5-Diffusers` | **162.45 GB**（81 文件） | 视频合成 |
| `depth-anything/Depth-Anything-V2-Large-hf` | ~1.3 GB | IDM 视觉骨干 |

**合计 ≈ 213 GB**，这是本轮无法跑通的直接原因（§5）。

---

## 2. 方法结构（按官方源码，不是按论文复述）

README 的定位很清楚：把 human→robot 当作 **virtual try-on**——保留运动、换掉“人物”这个载体。

| 阶段 | 官方实现 | 输入 → 输出 |
|---|---|---|
| ① Preprocessing | `preprocessing/prepare_human_clip.py`：HaWoR 手部重建 + SAM3 手臂/物体 mask + 关键帧选择 + 手部骨架重定向到目标机器人 | 人类视频（每视角一段）→ `<episode>/meta.json`、`hands.npz`、`keypoints_<view>.npz`、`keyframes.json`、`mask_<view>.mp4` |
| ② Keyframe translation | `scripts/infer_keyframes.py`：FLUX.2-[klein] 9B + 官方 LoRA | 关键帧 + 机器人参考图 → `keyframe_<view>_<frame>.png` |
| ③ Video synthesis | `scripts/infer_video.py`：LTX-2.5 + in-context LoRA，骨架流条件 | 关键帧 + 骨架流 → `video_<view>.mp4`（20 fps，1024×576/视角） |
| ④ Action labeling | `scripts/label_actions.py` + `scripts/correct_wrists.py`：DA-V2-L + flow-matching 动作头，再用重建的人手手腕修正腕部 | 生成的机器人视频 → `actions.npy`、`states.npy` |

四阶段**各自独立进程**（`run_pipeline.py` 的 `python.<stage>` 指定解释器），因为三者依赖的库版本不同。

### 2.1 官方参数（`configs/`，未改）

| 阶段 | 关键参数 |
|---|---|
| preprocess | `fps: 20`（人类片段重采样到 20 fps）、`retarget: true`、子阶段 `hand_recon / keyframes / masks` |
| image | `configs/image/infer.yaml`，`views: auto \| stereo \| mono` |
| video | `resolution: [1024, 576]`、`fps: 20`、`frames_range: [49, 145]`、`two_stage.mode: same_res`（8 步 + 3 步精修）、`stereo: true`、`mask_human: true`、`seed: 0` |
| idm | `configs/idm/label.yaml`，DA-V2-L + flow-matching head |

### 2.2 单目支持（与 LIBERO-Ego 的匹配点）

- `configs/video/infer.yaml` 的 `input.stereo: true|false`，`infer_video.py:100` 里
  `groups = [views] if cfg.input.stereo and len(views) == 2 else [[v] for v in views]`
  ⇒ **视角数不为 2 时自动逐视角单独生成**，单目路线是官方支持的。
- `configs/image/infer.yaml` 的 `views: mono` 明确支持单视角。
- `run_pipeline.py:59` 的 `views = list(cfg.input.videos)` ⇒ 只传一个 `input.videos.left` 即为单目。

因此 LIBERO-Ego 可以走**官方单目路线**，不需要伪造双目输入。

---

## 3. 官方配置核实（`configs/pipeline.yaml`）

```yaml
output_dir: runs/demo
embodiment: null            # 目标机器人 YAML
idm_embodiment: null
input:
  videos: {}                # {view: human mp4}
  caption: ""
  hands: null               # 已有 hands.npz 时跳过 HaWoR
  object_prompts: []
reference: {}               # {view: 机器人参考图}
checkpoints:
  image_base: black-forest-labs/FLUX.2-klein-base-9B
  image: null
  video: null
  idm: null
python: {preprocess: python, hawor: python, image: python, video: python, idm: python}
hawor_root: null
stages: [preprocess, keyframes, video, actions]
mask_human: true
```

在服务器上用本环境解析验证通过（`omegaconf` 读出 11 个顶层键，`stages` 为四阶段）。

**embodiment 是硬前提**：`configs/embodiments/gr1.yaml` 里 `model_path: path/to/GR1T1_fourier_hand_6dof.urdf`，
注释明确写着 *"not distributed here"*。也就是说要用官方方法，必须自备目标机器人的
**MuJoCo URDF + 17 个手部关键点定义 + 相机内外参 + retarget 关节列表**。

---

## 4. 环境

```bash
cp -a environments/mitty environments/robotryon          # 复用 CentOS 7 兼容性成果（torch 2.6.0+cu124）
rm -f environments/robotryon/lib/python3.12/site-packages/sitecustomize.py
environments/robotryon/bin/python -m pip install --no-binary=:all: -e "repositories/robotryon[gen]"
```

| 项 | 实测 |
|---|---|
| Python | 3.12.16 |
| torch | 2.6.0+cu124（官方建议 2.5，2.6 可用） |
| diffusers | **0.40.0.dev0**（按 Demo 钉的 git revision `90b4e34` 安装；PyPI 0.43 的 ltx2 是坏的） |
| transformers | 5.15.0（Demo 钉版本）+ tokenizers 0.22.2 |
| `import robotryon` | 通过 |
| 配置解析 | `configs/pipeline.yaml` 通过 |

### 4.1 依赖冲突：`diffusers.pipelines.ltx2` 无法导入（已用官方 Demo 的钉版本复现）

官方 Demo Space（`RyanL22/RoboTryOn`）的 `requirements.txt` 才是真实环境：

```
torch==2.8.0  torchvision==0.23.0
diffusers @ git+https://github.com/huggingface/diffusers@90b4e34e79a86ec5e7f2437634fe95ecd2108796
transformers==5.15.0  peft==0.20.0  accelerate==1.14.0  numpy<2
```

注意 **diffusers 是 git revision，不是 PyPI 版本** —— 这解释了为什么 PyPI 上的 0.43.0 里 `ltx2` 模块是坏的。
我按这个 revision 重装后，`diffusers` 变成 `0.40.0.dev0`，然后一路追到了真正的死锁：

| 组合 | 结果 |
|---|---|
| diffusers 0.43.0（PyPI）+ hub 2.6.0 | `ltx2` 模块要求 `huggingface-hub<1.0`，而 0.43 要求 `>=1.32` → 冲突 |
| diffusers@90b4e34 + hub 0.36.2 | 版本门通过，但下一步缺 `Gemma3ForConditionalGeneration` → 需要 transformers 5.x |
| + transformers 5.15.0 | 报 `cannot import name 'is_offline_mode'` → 又要求 hub ≥ 1.0 |
| + hub 1.33.0 / tokenizers 0.22.2（最终状态） | transformers 5.15 正常，`image`/`idm`/`embodiment` 均可 import，**`ltx2` 仍要求 hub<1.0** |

也就是说：**`ltx2` 的版本门（`hub<1.0`）与 transformers 5.15 的硬需求（`hub>=1.0`）互斥**，
即使用官方 Demo 钉的版本组合也无法同时满足。这是上游发布物的不一致，不是我们的环境没配对。
（可能他们的 Demo 只在镜像里带了一个打过补丁的 diffusers；仓库没有暴露这个补丁。）

本轮按 prompt「不擅自改人家代码」的要求：**记录、不硬改**。
`robotryon.{embodiment,skeleton,image,idm}` 四个子模块导入正常，说明图像阶段与 IDM 阶段的代码可用。

<details><summary>最初在 PyPI 版本上的报错（保留作为证据）</summary>

### 4.1.0 依赖冲突：`diffusers.pipelines.ltx2` 无法导入

`src/robotryon/video/pipeline.py:36` 直接 `from diffusers.pipelines.ltx2 import LTX2InContextPipeline`。
实测（diffusers 0.43.0，PyPI 最新）：

```
RuntimeError: Failed to import diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora ...
huggingface-hub>=0.24.0,<1.0 is required for a normal functioning of this module,
but found huggingface-hub==2.6.0
```

而 `diffusers 0.43.0` 自身要求 `huggingface-hub>=1.32`。两条约束互相矛盾 ——
**上游 0.43 发布版里的 ltx2 模块版本门是坏的**。降到 hub 0.36.2 会让 diffusers 直接 import 失败
（`cannot import name 'resolve_revision'`）。所以视频阶段的阻塞**不只是权重**，还有这个依赖冲突；
上游大概率是自己钉了某个 git revision，需要按其训练环境还原。本轮按「不改人家代码」的原则只记录、不硬改。

`robotryon.{embodiment,skeleton,image,idm}` 四个子模块导入正常，说明图像阶段与 IDM 阶段的代码是可用的。

### 4.2 目标机器人资产：唯一的真实缺口（已用代码验证）

`load_embodiment()` 有两个前置条件，都用官方代码跑出来了：

1. **mujoco 版本硬校验**：
   ```
   RuntimeError: mujoco 3.1.6 != 3.11.0: newer versions break site-based camera poses
   without an error. Install mujoco==3.11.0 or set ROBOTRYON_ALLOW_ANY_MUJOCO=1.
   ```
   而 `mujoco==3.11.0` 在 PyPI 上不存在（见 §4.3）。官方自己给了逃生开关
   `ROBOTRYON_ALLOW_ANY_MUJOCO=1`，属于“按作者提供的方式绕过”，不算改代码。
2. 设了开关后，卡点变成一个干净的文件缺失：
   ```
   FileNotFoundError: robot model not found: configs/embodiments/path/to/GR1T1_fourier_hand_6dof.urdf
   ```

`load_spec()` 本身解析官方 `gr1.yaml` 完全正常：44 个关节、左右手 17 个关键点、
`ego_view` 相机、retarget 关节表都在。也就是说 **spec 这一层我们能用，缺的只是 URDF 文件本身**。

另外：`gr1.yaml` 的手部有 17 个关键点（5 指），是**灵巧手**形态；MuJoCo 自带的 Franka Panda 是
两指夹爪，无法提供这套 17 点骨架与手指 retarget 关节，因此 **Panda 不能作为本方法的 target embodiment**
（这一点修正了我最初的设想：不是“随便找个 URDF”就行，必须是有多指手的机器人）。

此外，官方 Demo Space 也只放代码与预处理的视频，说明里明确写着
“neither the embodiment models nor the text encoders are needed here”，
即 **URDF 在仓库、权重仓库、Demo Space 三处都没有分发**。

### 4.3 官方依赖的一处硬错误

```
ERROR: Could not find a version that satisfies the requirement mujoco==3.11.0
       (from versions: 3.0.0 … 4.1.0)
```

`pyproject.toml` 的 `preprocess` extra 要求 **`mujoco==3.11.0`，而 PyPI 上不存在这个版本**（最高 4.1.0）。
这是上游打包错误，不是我们的环境问题。本环境已有 `mujoco 3.1.6`（Phase 2 验证可用），
因此只安装了 `[gen]` extra；`preprocess` 阶段若要跑需要另行处理（记录为限制，不擅自改人家代码）。

---

## 5. 为什么这一轮跑不出视频（量化）

| 阻塞 | 数值 | 说明 |
|---|---|---|
| **基础模型体积** | **211.71 GB**（49.26 + 162.45） | 服务器无外网，只能经隧道从 hf-mirror 拉；实测 **5–9 MB/s** ⇒ 需要 **6.5–12 小时**，远超本窗口 |
| **官方 ckpt** | 3.98 GB | 未下完（见 §5.1）——通道在后半段掉到 0.5 MB/s |
| **目标机器人 URDF** | 未分发 | `gr1.yaml` 需要 Fourier GR1T1 + 6-DoF 手 URDF；官方不提供，需自备 |
| **HaWoR** | 独立环境 + 仓库 | 官方要求单独安装（`--hawor_root`、`--hawor_python`） |
| **SAM3** | 已有 | Phase 2 已装好并验证 |
| **分阶段环境** | 官方建议每阶段一个 env | image/video 的 diffusers 版本要求不同（≥0.39 / ≥0.40）；本环境用 0.43 同时满足 |

### 5.1 官方 ckpt 的下载过程（已完成，但中途被我误伤过一次）

这一项本来在 8–13 分钟内就能完成，但出现了两件事：

1. **通道速率不稳定**：同一条隧道在前面测到 8–9 MB/s，之后掉到 0.5–5 MB/s，
   45 个分片 worker 大部分静默退出（没有任何报错），导致总量停在同一位置不动。
2. **我的一次误操作**：为了绕过分片 worker 失效，我删掉了三个大文件的 `.part_*` 分片，
   打算改用整文件 `-C -` 续传；但 `-C -` 只能续传**已存在的目标文件**，而数据都在分片里，
   于是这 ~3.0 GB 的已完成字节被一起删掉，只能从 0 重下。
   这是我的操作错误，不是上游或环境问题。续传脚本 `scripts/robotryon/fetch_official.sh` 不受影响，
   重跑即可从头恢复。

**结局**：误删之后改用整文件 `curl -C -` 重下，22:38 补齐 **7/7**（4.0 GB），并做了 safetensors 头校验。
整个过程暴露的问题是“分片 worker 会静默退出、需要能续传的清理流程”，已写进 `fetch_official.sh` 的使用说明。

计算一下时间轴：本窗口约 70 分钟，其中 13 分钟用于下载 3.98 GB 官方权重，剩下不足 1 小时，
而基础模型即使按最快 9 MB/s 也需要 6.5 小时。**这不是“没尝试”，是物理带宽不够。**

按论文方法，缺任何一项都不能出正确结果：
没有 FLUX.2-klein 就没有关键帧翻译；没有 LTX-2.5 就没有视频合成；没有 URDF 就无法把人体骨架重定向到目标机器人。

---

## 6. 本轮实际完成的产物

| 产物 | 路径 |
|---|---|
| 官方源码（固定 commit） | `repositories/robotryon` @ `ba0b2dd` |
| 官方权重（4/7 已完成校验，其余部分下载） | `checkpoints/robotryon/RoboTryOn/` |
| 独立环境 | `environments/robotryon/`（py3.12 / torch 2.6 / diffusers 0.43） |
| 安装与解析日志 | `logs/robotryon/pip_gen.log`、`logs/robotryon/clone.log`、`logs/robotryon/dl_ckpt2.log` |
| 下载与校验脚本 | `scripts/robotryon/fetch_official.sh` |
| 本报告 | `docs/phase4_robotryon_report.md` |

---

## 7. 若继续，需要的下一步（按顺序）

1. **下载两个基础模型**：`FLUX.2-klein-base-9B`（49.26 GB）与 `LTX-2.5-Diffusers`（162.45 GB）。
   按实测 8 MB/s 约 7.4 小时；建议挂后台过夜，用 `finalize_download.py` 式分片拼接校验。
2. **补一个目标机器人 embodiment**：URDF + 17 关键点 + 相机参数 + retarget 关节。
   我们没有 Fourier GR1 的资产；最小的可行选择是用 MuJoCo 自带的 **Franka Panda**（Phase 2 已验证可渲染）
   写一份 `configs/robotryon/panda.yaml`——这属于 prompt §5 允许的“提供目标机器人资产与配置”，不是改算法。
3. **单目输入适配**：把 LIBERO-Ego 的 25 fps 片段按官方 `fps: 20` 重采样，单视角传入
   `input.videos.ego_view`，并准备一张 Panda 参考图（`scripts/make_reference.py` 需要一段该机器人的 episode；
   没有的话需手工渲染一张白底机器人图，记录为数据适配）。
4. **HaWoR** 单独环境安装（依赖 MANO，Phase 2 已有授权与权重）。
5. 先跑 stage ①②③（`stages=[preprocess,keyframes,video]`），确认能出视频，再考虑 ④ IDM。

---

## 8. 与论文描述的一致性（诚实结论）

- 代码结构与论文一致：四阶段、virtual try-on 的“保运动换载体”思路、骨架流条件、IDM 打标签，均可在源码中对上（§2）。
- **未执行**任何阶段，因此不能声称“复现成功”；本轮交付的是**可复现的前置条件 + 明确的阻塞证据**。
- 按照 prompt §7 的要求，没有为了让画面好看而改模型、扫描超参或设计后处理；也没有伪造双目输入或使用真值几何。

---

## 9. 与 Ego2Robot / Mitty 的关系

本阶段**没有修改**前两个阶段的任何代码、配置或产物：

| 方法 | 状态 | 是否需要本阶段的基础模型 |
|---|---|---|
| Ego2Robot canonical | 已冻结（3 条样例，有效率 87.5–90.6 %） | 否 |
| Mitty epic_5B | 已冻结（3 条样例，27 474 MiB 峰值） | 否 |
| RoboTryOn | 环境与权重就绪，推理受阻 | 是（211.71 GB） |

三者的并排预览页仍以 Phase 2/3 的既有页面为准，本阶段无新增生成视频可放入。
