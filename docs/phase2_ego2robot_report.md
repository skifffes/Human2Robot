# Phase 2 报告 — Ego2Robot Baseline on LIBERO-Ego

> 执行时间：2026-12-05 12:42 – 15:00（UTC+8，硬性停工）
> 机器：`lijh@222.29.51.96`（5×A40 / CentOS 7 / 80 线程 / 251 GiB）
> 项目根：`/scratch2/lijh/Human2Robot`
> 上游源码：`www-Ye/ego2robot_blog` @ `244a4ee02f02b2e93e94a81f27963597e0815ce6`

---

## 0. 结论先行（不夸大）

| 目标（prompt §11） | 状态 |
|---|---|
| 1. Ego2Robot 实际安装 + 可复现环境 | ✅ **完成**。独立 Python 3.12 + torch 2.6.0+cu124 在 **glibc 2.17** 上跑通，CUDA 可用 5 卡；4/4 项自检为**真实前向推理**，非 import 检查 |
| 2. 官方示例运行结果 | ⚠️ **官方未提供自包含示例**。仓库 `assets/` 只有项目页媒体，`configs/*.yaml` 全部指向外部数据集（EgoDex / ViTRA / EgoVerse），无随仓库附带的可运行 demo。按 prompt §6 转为**分模块测试**（见 §5） |
| 3. 至少一条 LIBERO-Ego 视频的真实转换结果 | ❌ **未完成**，卡在官方 pipeline 的两个必需第三方权重（SAM 3 gated、MANO 需注册授权）。已产出**真实中间结果**：官方 `depth_pose` 阶段在 **5 条**测试视频上全部完整跑通（深度 + 相机位姿 + 内参），见 §6 |
| 4. 五条视频 | ❌ 未做（上游阻塞） |
| 5. 各阶段可视化 | 🟡 **部分**：深度图、相机轨迹、RGB↔深度对比、机器人 RGB/Depth/Mask 渲染（§6/§7） |
| 6. 原始视频与机器人视频对比 | ❌ 无机器人视频可对比 |
| 7. 命令 / 配置 / 源码 / 权重版本 | ✅ 完成（`docs/phase2_versions.md`、`checkpoints/ego2robot/weights_status.json`） |
| 8. 耗时、显存、失败率、问题分析 | ✅ 完成（§8/§9） |
| 9. 中文实验报告 | ✅ 本文件 |
| 10. 本机可浏览的结果页 | ✅ `outputs/ego2robot/report/index.html`（1.5 MB，相对路径，可整目录拷到 Windows） |

**一句话总结**：环境在 CentOS 7 这种老系统上被彻底打通了（这是本阶段最难的一块），官方 pipeline 的**第一个模型阶段 `depth_pose` 已在真实 LIBERO-Ego 视频上跑出真实结果**；但 `hand` / `arm_segmentation` 两个阶段被**官方权重获取权限**卡死，因此没有生成最终机器人视频。这是**授权/数据依赖问题**，不是环境问题，也不是方法本身失败。

三种成功状态按 prompt §8 严格区分：

| 状态 | 是否达成 |
|---|---|
| **Pipeline success**（程序跑完、产出可解码视频） | ❌ 未达成（被 SAM 3 / MANO 阻塞） |
| **Visual success**（机器人替换自然） | ❌ 无视频 |
| **Interaction consistency**（接触时序合理） | ❌ 无视频 |

---

## 1. 环境兼容性：CentOS 7 / glibc 2.17 上跑通 torch 2.6 + MuJoCo EGL

### 1.1 实测到的问题（都验证过，不是照抄文档）

| 项 | 实测值 | 影响 |
|---|---|---|
| glibc | **2.17** | PyTorch ≥2.6 的 PyPI wheel 是 `manylinux_2_28`（要 glibc 2.28），**直接装会在 import 时报 GLIBC 版本错误** |
| gcc / g++ | 4.8.5 | 默认 C89，任何需要编译的 sdist（pillow / scipy / numpy）都会编译失败 |
| libstdc++ | 最高 `GLIBCXX_3.4.19` | 新 wheel 若链接新 ABI 会失败 |
| CUDA Toolkit / nvcc | **不存在**（只有驱动 550.120） | 任何要现场编译 CUDA 扩展的包都不可行 |
| EGL / OpenGL | `libEGL_nvidia.so.550.120` 等**存在** | MuJoCo 无头渲染可行（关键） |
| docker | 有二进制但 **无 socket 权限**（`permission denied`） | 容器方案排除 |
| apptainer / singularity | **不存在** | 容器方案排除 |
| 系统 python | 2.7.5（无 python3） | 必须自建解释器 |
| GitHub | **本阶段已可直连**（`github.com` 200，与 Phase 1 不同） | 可在服务器直接 clone |
| conda | `.bashrc` 指向的 `/opt/anaconda3` **已不存在** | 用现成的静态 `micromamba 2.10.0` |

### 1.2 解决办法（全部落在项目盘，未动系统）

1. **解释器**：用服务器已有的静态 `micromamba`
   （`/scratch/lijh/SkillHandoffBench/envs/_mm/micromamba`）在
   `environments/ego2robot` 建 **Python 3.12.16**，`MAMBA_ROOT_PREFIX` 与 `PIP_CACHE_DIR` 全部指向 `/scratch2`，不写 `/scratch`。
2. **避开 glibc 2.28**：不装 PyPI 最新 torch，改为
   `torch==2.6.0 + torchvision==0.21.0`（`download.pytorch.org/whl/cu124`）。
   实测其 `libtorch_cpu.so` 只要求 **最高 `GLIBC_2.16`**，在 2.17 上可用 —— 这是本阶段最关键的一次判断。
3. **所有"会退回源码编译"的包一律钉到仍提供 manylinux2014 wheel 的版本**，
   而不是让 pip 去编译（gcc 4.8.5 编不过）：
   `numpy==1.26.4`、`pillow==10.4.0`、`scipy==1.14.1`、`pandas==2.2.3`、
   `scikit-image==0.24.0`、`matplotlib==3.9.4`、`opencv-python==4.10.0.84`、
   `pyarrow==17.0.0`、`mujoco==3.1.6`；并统一用 `--only-binary=:all:` 让不兼容**快速失败**而不是默默编译。
4. **opencv**：系统没有 `libX11.so.6`，`opencv-python` import 直接失败 →
   换成 `opencv-python-headless`（同一 `cv2` 模块，无 X 依赖）。
5. **pycolmap**（DA3 的 `utils/export` 会 eager import）：PyPI 无此平台 wheel
   → 用 micromamba 从 **conda-forge** 装 `pycolmap 3.11.1`，是**真依赖**，没有打桩。
6. **用户级 site-packages 污染**：`~/.local/lib/python3.12/...` 会混进新 env，
   导致 `huggingface_hub` 缺 `idna`、`httpx2` 等 → 统一 `PYTHONNOUSERSITE=1` 并把依赖装进 env 自身。
7. **ffmpeg**：系统无 ffmpeg/ffprobe，官方 `depth_pose` 阶段会调用 `ffmpeg` 命令 →
   用 `imageio-ffmpeg` 自带静态 **ffmpeg 7.0.2** 软链为 `environments/bin/ffmpeg` 并前置到 `PATH`。
8. **MuJoCo 无头渲染**：必须 `MUJOCO_GL=egl`（`osmesa`/`glfw` 均失败，实测报
   `gladLoadGL error` / `_mjr_context` 缺失）。设该变量后 640×480 RGB/Depth/Mask 全部渲染成功。

### 1.3 环境自检结果（4/4，全部是真实推理）

`outputs/ego2robot/env_check/verify_env.json`（脚本 `scripts/ego2robot/verify_env.py`）

| 检查 | 结果 | 实测数据 |
|---|---|---|
| `torch_cuda` | ✅ 3.4 s | torch 2.6.0+cu124，A40，CC (8,6)，47.6 GB，2048×2048 matmul 通过，bf16 支持 |
| `depth_anything_3_inference` | ✅ 7.6 s | **真实前向**：3 帧 640×480 输入 → 深度 (3,378,504)，深度范围 [0.04, 1.83]，输出含 extrinsics (3,4,4) 与 intrinsics (3,3,3) |
| `mujoco_headless_render` | ✅ 1.3 s | 官方 `panda/scene.xml`，nbody/nq/nu 正常，640×480 渲染成功（`pixel_std≈40`） |
| `ik_stack` | ✅ 0.02 s | `mink` + `daqp` + `quadprog` 可用 |

---

## 2. 源码获取与版本（含 submodule / 第三方）

服务器本阶段**已能直连 github.com**，因此全部在服务器 clone（未使用任何来源不明的镜像）：

| 仓库 | commit SHA | 用途 |
|---|---|---|
| `www-Ye/ego2robot_blog` | `244a4ee02f02b2e93e94a81f27963597e0815ce6` | 官方 pipeline（2026-11-02 "Add Ego2Robot synthesis and RoboTwin evaluation code"） |
| `ByteDance-Seed/Depth-Anything-3` | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` | `depth_pose` |
| `facebookresearch/sam3` | `31cb7e624e4fe95301b1be1d4e809111593d2e45` | `arm_segmentation`（权重 gated） |
| `sczhou/ProPainter` | `326782529a63d997cab80ab21439b92ed422b3d3` | `hand_inpaint` |
| `rolpotamias/WiLoR` | `fcb911312a38fa8badd30d9656a167485d61b8f9` | `hand` 后端 |
| `chen-si-cs/AnyHand` | `87498753443b2b1834e128ee25fc220df9cf4059` | `hand` |

路径：`repositories/ego2robot/`，第三方在其 `third_party/` 下（官方 `.env.example` 约定的位置）。
完整清单见 [`docs/phase2_versions.md`](phase2_versions.md)。

### 2.1 官方 README 与实际代码的差异（需注意）

- README 写 **Python 3.12+ / PyTorch 2.7+ / CUDA 12.6+**；实测 **torch 2.6.0+cu124 完全够用**，
  且是 glibc 2.17 上唯一现实选择。
- README 的 raw-video 入口是 `configs/arx.yaml`，但该配置默认
  `known_intrinsics: true` 且要求 `ARX_CAM_INTRINSICS` / `ARX_CAM_EXTRINSICS` /
  `ACONE_SCENE_XML` —— 即**官方 raw-video 流程假设相机已标定**。
  这与 LIBERO-Ego（相机随头部运动、无标定）不一致，本阶段用 `known_intrinsics=false`
  让 `depth_pose` 从 RGB 自己恢复相机位姿，符合 RGB-only 约束。

---

## 3. 权重获取状态（`checkpoints/ego2robot/weights_status.json`）

| 模型 | 用途 | 官方来源 | 实测 HTTP | 状态 |
|---|---|---|---|---|
| **DA3-LARGE-1.1**（1.64 GB） | `depth_pose` | `hf-mirror.com/depth-anything/DA3-LARGE-1.1` | 200 | ✅ **已下载**，sha256 已记录 |
| **SAM 3**（`sam3.pt`） | `arm_segmentation` | `hf-mirror.com/facebook/sam3` | **403** | ❌ **gated: manual approval**，需你账号申请授权后提供 token |
| **WiLoR**（`wilor_final.ckpt` 2.56 GB + `detector.pt`） | `hand` 后端 | `hf-mirror.com/rolpotamias/WiLoR` | 200 | ⏸ 可下载但**依赖 MANO**，故未下（避免无意义带宽） |
| **MANO**（`MANO_RIGHT.pkl`） | `hand`（mesh） | `mano.is.tue.mpg.de` | 200（网页） | ❌ **注册授权制**，无法自动化下载 |
| **AnyHand checkpoints** | `hand` | GitHub 仓库不含权重 | 200 | ❌ 依赖 MANO |
| **ProPainter**（`ProPainter.pth` + RAFT） | `hand_inpaint` | Google Drive | — | ❌ 需交互式下载，服务器侧不可达 |

只有先把 SAM 3 与 MANO 解决，才能在服务器上跑完 `hand → arm_segmentation → hand_inpaint → robot_inpaint`。

---

## 4. RGB-only 输入适配器（严格遵守 `rgb_only_policy`）

新增 `scripts/ego2robot/libe_rgb_dataset.py`：整个 Phase 2 中**唯一**读取 LIBERO-Ego 元数据的地方，并且

- **只**读取 manifest 里 8 个字段：`episode_id / task_suite / instruction / width / height / fps / num_frames / duration_seconds`；
- **从不打开** HDF5（`hand_pos`、`hand_quat`、`hand_radius`、`hand_valid`、`camera_K`、`camera_c2w` 一个都不读），也不使用 `calibration/*.json`；
- 内置**白名单断言**：若记录里出现任何几何字段或禁止词，**直接抛异常**（fail loud），不会静默"变好"；
- 输出两份文件：
  - `model_input.json` —— 模型真正被允许看到的全部信息（episode_id / instruction / 视频名 / fps / 帧数 / 宽高 / 时长）；
  - `meta.json` —— 溯源信息（源 fps、帧映射表、resize/pad/crop 参数，本阶段均为 `null`）。

### 4.1 视频预处理（prompt §7.3）

slot 15 (`libero_object/task02/demo_34`) 实测：

| 项 | 值 |
|---|---|
| 原始 | 293 帧 @ **62.5 fps**，640×480，4.688 s |
| 派生 | **117 帧 @ 25 fps**，640×480，117/25 = **4.68 s** |
| 时间保真 | 输出帧 k ← 源帧 `round(k·62.5/25)`，**真实播放时间不变**（不是改 FPS 让动作加速/减速） |
| resize / pad / crop | **均无**（保持原始宽高比与像素） |
| 原始文件 | **未改动**，派生视频单独存放 |

---

## 5. 官方示例：是否为自包含可运行样例

**不是。** 证据：

- 仓库 `assets/` 只有 9 个项目页媒体文件（`ego2robot_video.mp4`、`fig1..fig6`、`grid_15robots.png` 等），**没有任何输入数据**；
- 所有 `configs/*.yaml` 的 `data_root_dir` 都指向外部数据集（EgoDex / ViTRA / EgoVerse / ARX），需另行下载；
- `scripts/batch_ego2r_prepare.sh` 要求先有 `SPLIT_DIR` / `pipeline_config.yaml`。

因此按 prompt §6 的后半句执行：**记录这一事实，并做分模块测试**（见 §6、§7），而不是造一个假 demo 冒充官方复现。

---

## 6. 真实运行：官方 `depth_pose` 阶段（slot 15）

这是本阶段**唯一实际跑通的官方 pipeline 阶段**，用的是官方 `DepthPoseProcessor` 原代码（经由官方 registry `load_processor_class('depth_pose')` 实例化），未重写算法。

### 6.1 关键发现：LIBERO-Ego 的"虚拟 MANO 手"确实被 DA3 正确感知

`viz/depth_contact_sheet.jpg`（5 帧抽样，近=亮）：渲染出来的 **虚拟手 + 手臂是场景里最近的物体**（最亮），桌面呈连续渐变，篮子/瓶子等物体轮廓清晰，墙面与天花板在最远处。这说明：

- DA3 不依赖"真实人手"的纹理先验，**对合成 MANO 手同样给出一致的前景深度**；
- 但这**不能**说明后续的 `hand` 阶段（AnyHand/WiLoR，训练自真实人手）也能识别虚拟手 —— 那是 §9 的未验证项。

### 6.2 实测数值（`viz/depth_pose.json`）

| 项 | 实测 |
|---|---|
| 深度帧数 | **117**（= 输入视频帧数，一一对应，无缺帧） |
| 深度分辨率 | 480×640（已上采样回原图尺寸） |
| 深度范围 | 0.025 – 1.828（**相对尺度**，DA3-LARGE 非 metric，`is_metric=0`） |
| 内参 | fx 336.25 / fy 334.35 / cx 320.0 / cy 240.0；hfov 1.521 rad (87.2°)、vfov 1.245 rad (71.3°)、focal 335.3 |
| 相机位姿 | `cam_extrinsics.npz`：`R_c2w(117,3,3)`、`t_c2w(117,3)`、`R_w2c`、`t_w2c`、`frame_indices(117,)` |
| 相机平移总量 | 0.0263（相对尺度，**不能当米用**） |
| 相机旋转总量 | **13.7°**（从头到尾的视角变化） |
| 耗时 | **9.9 s**（117 帧，`depth_stride=8` → DA3 实际只吃 16 帧，其余线性插值） |

> ⚠️ **重要限制**：DA3-LARGE 输出的是**相对深度/相对位姿**，没有真实米制尺度。后续 `robot_inpaint` 的深度合成需要米制尺度，这一点必须在正式实验里单独解决（例如 DA3 **metric** 变体 `DA3METRIC-LARGE`，或从单目尺度恢复）。本阶段如实记录，未做假设。
>
> 📝 自查记录：可视化脚本最初用 `np.trace(A, axis1=0, axis2=1)` 统计相对旋转，轴选错，
> 导致 5 条视频都报"90.0°"。已改成 `axis1=1, axis2=2`（`A = R0ᵀR_t`），数值才变得有区分度（见下表）。
> 这条错误只影响我自己的可视化工具，不影响官方 `depth_pose` 的输出文件。

### 6.3 五条固定测试视频：`depth_pose` 全部跑通

按 prompt §9 的 5 条固定 video（**不改动** smoke-test 列表），逐条跑 `depth_pose`：

| slot | episode | 测试重点 | 输入@25fps | 深度帧 | 深度范围(相对) | 相机旋转 | 相机平移(相对) | focal |
|---|---|---|---|---|---|---|---|---|
| 15 | `libero_object/task02/demo_34` | 基础抓放 | 117 | **117** | 0.025 – 1.828 | 13.7° | 0.0263 | 335.3 |
| 12 | `libero_object/task01/demo_17` | 大相机运动 | 117 | **117** | 0.079 – 4.348 | 26.9° | **0.4361** | 322.7 |
| 13 | `libero_object/task02/demo_23` | 强遮挡 | 121 | **121** | 0.028 – 1.887 | 9.0° | 0.0197 | 334.9 |
| 14 | `libero_object/task00/demo_08` | 手部频繁出画 | 136 | **136** | 0.009 – 1.612 | 28.1° | 0.0375 | 345.7 |
| 10 | `libero_goal/task00/demo_11` | 左手 + 抽屉 | 125 | **125** | 0.194 – 2.802 | 22.6° | 0.3094 | 358.7 |

两条 sanity check（仅作一致性检查，不是精度评估，因为没有真值位姿）：

1. 每条视频的**深度帧数 == 输入帧数**，无一缺帧。
2. 标为"大相机运动"的 slot 12，DA3 独立恢复出的平移确实**最大**（0.436，比最小的 slot 15 大一个数量级）；
   标为"强遮挡/运动小"的 slot 13 平移最小。（注意：DA3 的相对平移不能跨 episode 直接比大小，但同量级差异仍能说明趋势。）

复现：`bash scripts/ego2robot/run_depth_pose_all.sh`（幂等，已处理的会跳过）。

### 6.4 对官方代码的唯一一处修改（已存 patch）

`patches/0001-depth-pose-is_metric-addict.patch`：

```diff
-                "is_metric": int(result.get("is_metric", 0)),
+                "is_metric": int(bool(result.get("is_metric", 0))),
```

原因：DA3 返回的 `prediction.is_metric` 是 **addict.Dict（空 dict）**，
`int({})` 抛 `TypeError`，导致阶段在**已经写完深度和位姿之后**崩在写 `cam_intrinsics.json`。
改成 `int(bool(...))` 语义不变（空 dict = False = 非 metric），只修类型。
**这是唯一的官方代码改动**，其余全部走配置/环境层。

---

## 7. 机器人渲染（MuJoCo 无头，官方 scene.xml）

`scripts/ego2robot/render_robot_scene.py` 直接加载官方 `ego2robot/robot/xml/<robot>/scene.xml`，产出 RGB / Depth / Mask 三份：

| 机器人 | RGB std | mask 覆盖率 | 深度范围 |
|---|---|---|---|
| **Panda**（LIBERO 对应形态，本阶段首选） | 40.28 | 5.52 % | 1.43 – 40.0 |
| FR3 | 39.95 | 6.01 % | 1.42 – 40.0 |
| UR5e | 33.54 | 7.53 % | 0.99 – 40.0 |

官方仓库内置 **16 种机器人形态**（`panda`、`franka_fr3`、`ur5e`、`kuka_iiwa`、`xarm7`、`trossen_vx300s` …），
`run_pipeline.py` 的默认 `robot` 就是 `Panda`，与 LIBERO 的两指夹爪设定一致 —— 这一点满足 prompt §7.4 的"优先 Panda"。

---

## 8. 阻塞项与证据（可复核）

| # | 阻塞 | 类别 | 证据 |
|---|---|---|---|
| 1 | **SAM 3 权重 gated** | 授权 | ① `curl .../facebook/sam3/resolve/main/config.json` → **HTTP 403**，HF API `"gated": "manual"`；② 官方阶段实测 `ModuleNotFoundError: No module named 'sam3'`；③ 我额外验证了「只装代码能不能跑」：sam3 的代码依赖链在本机也缺件（先缺 `pkg_resources`，装 `setuptools<81` 后缺 `iopath>=0.1.10`，而 pip 镜像最高只有 0.1.9），**但即使依赖补齐，`sam3.pt` 仍然 403**，所以没有继续在这里耗时间 |
| 2 | **MANO 需注册** | 授权 | `mano.is.tue.mpg.de` 为 per-user 注册 + 许可协议，无法脚本化下载；WiLoR/AnyHand 的 mesh 依赖它。阶段实测：`ModuleNotFoundError: No module named 'anyhand'`，且 `WiLoR/pretrained_models/` 只有两个 yaml，无 `.ckpt` |
| 3 | **ProPainter 权重在 Google Drive** | 网络/交互 | 服务器侧无法自动下载；且其上游 `arm_segmentation` 已阻塞，单独下也无意义 |
| 4 | **DA3 相对尺度** | 方法/数据 | `is_metric=0`，深度/位姿无米制尺度；`robot_inpaint` 的深度合成需要真实尺度。已着手量化（见 §11.3）：换 `DA3METRIC-LARGE` 后深度中位数 2.57、p2–p98 = 0.35–3.78，量级合理，但该 checkpoint **不返回 focal/hfov**（`focal=null`），因此不能单独替代 `depth_pose` |
| 5 | **官方 raw-video 配置假设相机已标定** | 数据格式 | `configs/arx.yaml` 要求 `known_intrinsics` + 内外参文件；LIBERO-Ego 无标定，已改用 `known_intrinsics=false` 从 RGB 恢复（符合 RGB-only） |

**这些都不是环境问题**——环境已经 4/4 通过真实推理。要推进只需要两件事：
① 你申请 `facebook/sam3` 的访问权限并提供 HF token；
② 你（或你的账号）接受 MANO 许可、把 `MANO_RIGHT.pkl` 放到 `repositories/ego2robot/third_party/WiLoR/mano_data/`。

---

## 9. 耗时与资源

| 项 | 实测 |
|---|---|
| 源码 clone（含 0.5 GB assets + 5 个第三方仓库） | ~5 min |
| 环境搭建（python 3.12 + torch 2.6 + 全套依赖，含两次失败重试） | ~25 min |
| DA3 权重下载（1.64 GB，hf-mirror） | ~4 min |
| `depth_pose` 单条 episode（117–136 帧，stride 8） | **~10 s/条**，5 条共约 **50 s** |
| DA3 前向（16 帧 @504px） | 1.2 – 1.4 s |
| MuJoCo 单机器人渲染（RGB+Depth+Mask） | ~1.3 s |
| 磁盘 | `repositories/ 2.4 G`（含 DA3 权重 1.6 G）、`environments/ 15 G`（含 pip/mamba 缓存）、`outputs/ 279 M` |
| GPU | 仅用 1 张 A40（`CUDA_VISIBLE_DEVICES=0`）；`depth_pose` 单条**峰值显存 6.05 GB**（`torch.cuda.max_memory_allocated`，卡上 46 GB 远未占满）；5 卡合并**未尝试**（本阶段无必要） |

---

## 10. 复现命令

```bash
ssh lijh@222.29.51.96 && cd /scratch2/lijh/Human2Robot

# 0) 环境变量（每个新 shell 都要设）
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/scratch2/lijh/Human2Robot/checkpoints/hf_cache
export PATH=/scratch2/lijh/Human2Robot/environments/bin:$PATH
PY=environments/ego2robot/bin/python

# 1) 环境自检（真实前向 + EGL 渲染，4 项）
$PY scripts/ego2robot/verify_env.py

# 2) RGB-only 适配器：LIBERO-Ego -> 25 fps 派生片段（不改原始视频）
$PY scripts/ego2robot/libe_rgb_dataset.py \
    --episode-id libero_object/task02/demo_34 --slot 15 --target-fps 25

# 3) 官方 depth_pose 阶段（经官方 registry 实例化官方 processor）
$PY scripts/ego2robot/run_stage.py --stage depth_pose \
    --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34 \
    --set depth_stride=8 da3_process_res=504

# 4) 深度 / 相机轨迹可视化
$PY scripts/ego2robot/visualize_depth_pose.py \
    --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34

# 5) 机器人无头渲染（RGB/Depth/Mask）
$PY scripts/ego2robot/render_robot_scene.py --robots Panda FR3 UR5e

# 6) 权重状态 + HTML 结果页
$PY scripts/ego2robot/weights_status.py
$PY scripts/ego2robot/build_report_html.py
```

结果页：`outputs/ego2robot/report/index.html`（整目录可直接拷到 Windows 打开）。

---

## 11. 下一步（建议顺序）

1. **解锁授权**（唯一硬阻塞）：申请 `facebook/sam3`（手动审批）+ 接受 MANO 许可。两件事都只需要账号操作，不需要改代码。
2. 解锁后按顺序跑：`hand` → `action` → `smoothing` → `arm_segmentation` → `hand_inpaint` → `robot_inpaint`，
   每个阶段都用 `run_stage.py` 单独跑、单独存中间结果（本阶段已把"分阶段驱动"这套脚手架做好）。
3. **尺度问题**：把 `depth_model` 换成 `DA3METRIC-LARGE`（同仓库另一权重）对比，或在 `robot_inpaint` 前做单目尺度对齐 —— 这是相对深度直接做深度合成会踩的坑。
4. **虚拟手识别率**：`hand` 阶段跑起来后，重点统计 prompt §7.5 要求的指标（有效检测帧比例、左右手误判、出画后跟踪、mesh 与 RGB 投影一致性、mask 是否误含物体）。LIBERO-Ego 是渲染 MANO 手，AnyHand/WiLoR 训练于真实人手，**这一步最可能出问题**，需要单独记录而不是直接绕过。
5. 首个样例通了再扩到 5 条（slot 12/13/14/10），最后才考虑多卡并行。

### 11.3 已提前量化的尺度问题（`DA3METRIC-LARGE` 实测）

因为"米制尺度"迟早要解决，本阶段在时间允许下先做了一次对照
（`scripts/ego2robot/compare_metric_depth.py`，输出 `outputs/ego2robot/env_check/da3_metric_compare.json`）：

| checkpoint | 深度中位数 | p2 – p98 | 是否声明 metric | focal / hfov |
|---|---|---|---|---|
| `DA3-LARGE-1.1`（pipeline 现用） | 0.86（相对） | 0.025 – 1.83 | `0` | 335.3 / 1.521 |
| `DA3METRIC-LARGE` | **2.57** | **0.35 – 3.78** | `0`（字段仍为空 dict） | **null / null** |

结论（对下一步很关键）：

1. 换 metric checkpoint 后，深度的**数值量级**明显更接近真实的米（8 帧中位数稳定在 2.3–2.9，无跨帧漂移），
   但它**不返回相机内参/位姿**，所以不能直接替换 `depth_pose`；现实做法是
   **`DA3-LARGE` 出位姿 + `DA3METRIC-LARGE` 出米制深度** 两者组合，或上 `DA3NESTED-GIANT-LARGE`（6.8 GB，未下载）。
2. 官方 wrapper 读的 `is_metric` 字段在两个 checkpoint 上都是空 dict，也就是说
   **不能靠这个标志判断尺度是否可信**，必须自己对深度分布做合理性检查 —— 这点已写进上面的表格。
3. 目前仍**没有真值**（LIBERO-Ego 不提供米制深度），所以"2.57 是米"只是量级合理性，不是精度验证。


---

## 12. 本阶段没有做的事（按约束）

- ❌ 没有训练任何模型、没有做 VLA/策略/闭环控制
- ❌ 没有安装 Mitty / HuRo / RoboTryOn 等其他方法
- ❌ 没有把原始视频上传到任何外部 VLM/API（`EGO2ROBOT_ALLOW_REMOTE_VLM` 保持 0）
- ❌ 没有用真实几何标注（HDF5 的 hand/camera 字段）去改进 RGB-only 结果
- ❌ 没有为了"看起来成功"而用 mock / 随机姿态 / 手工视频冒充官方复现
- ❌ 没有修改系统驱动、CUDA、glibc，没有 sudo，没有动别人的进程/数据
- ❌ 没有启用服务器上的 mihomo、没有改全局代理、没有建反向隧道

---

# 附：2026-12-06 续作（SAM3 授权到位后）

阶段 2 主报告停在"SAM3 gated / MANO 未授权"。后续授权陆续通过，本日补做了下面这些，**结论与前面不冲突，只是把两个阻塞项解开了**。

## A. 两个授权项的实际状态

| 项 | 状态 | 实际动作 |
|---|---|---|
| **MANO v1.2** | ✅ 已拿到（注册审核通过） | 从官方 zip 取出 `MANO_LEFT.pkl` / `MANO_RIGHT.pkl`（各 3.64 MB）→ 放到 `third_party/WiLoR/mano_data/`；左右手都在，`is_rhand=True/False` 均可加载（778 verts / 1538 faces） |
| **SAM 3** | ✅ 授权通过（第一次申请被拒，重新申请通过） | `sam3.pt` 3.29 GB，sha256 `9999e234…c9e`，与本地一致；软链到 `third_party/sam3/checkpoints/sam3/sam3.pt` |
| **AnyHand 包** | ❌ 仍不可用 | 仓库里没有可安装的 `anyhand` 包（`HaMeR/`、`WiLoR/` 是空目录，即未拉取的子模块），所以 `hand_backend: anyhand` 这条路走不通；只能用 `hand_backend: wilor` |

## B. 服务器网络变为"只能内网"后的应对

12-06 晚起，服务器**对外网完全不通**（pypi / hf-mirror / huggingface 全部 `000`），但内网 SSH 正常。因此所有依赖改为 **Windows 侧下载 → scp 上机 → 离线安装**：

- 权重：`sam3.pt` 3.29 GB，scp 约 11 MB/s，5 分钟传完，sha256 校验一致。
- Python 包：`pip download --platform manylinux2014_x86_64 --python-version 3.12 --only-binary=:all: --no-deps` 在 Windows 上抓 wheel，再 `pip install --no-index --no-deps /tmp/wheels/*.whl`。

本轮额外解决的两个**真实环境坑**（都不是改模型）：

1. **MANO 读不出来 → chumpy 链条**
   `smplx` 读 MANO 的 `*.pkl` 需要 `chumpy 0.70`，它在 py3.12 上连坏三处：
   - 缺 `six` → 从项目 `.venv`（py3.9）里复制 `six.py` 过来（纯 Python，版本无关）
   - `inspect.getargspec` 在 3.11 被删 → 别名到 `getfullargspec`（两者都有 `.args`）
   - `from numpy import bool, int, float, ...` 在 numpy≥1.24 被删 → 把内建类型补回 `np`
   后两条都写在 **`sitecustomize.py`**（环境内、`import` 时自动生效），**没有改任何上游源码**。

2. **SAM3 首次运行被 triton 卡住两次**
   - `fatal error: cuda.h: No such file` → 用 torch 自带的 `nvidia/cuda_runtime/include` 加到 `CPATH`
   - `fatal error: stdatomic.h: No such file` → CentOS 7 的 **gcc 4.8.5 没有 C11 头**；而 triton 的 `driver.c` 只是 `#include` 了它、**并没调用任何 atomic API**，所以放了一个空实现头 `environments/compat/include/stdatomic.h` 到 `CPATH`。
   之后 SAM3 正常加载（3.29 GB checkpoint）并跑完。

## C. `arm_segmentation` 阶段：**首次真实跑通**（slot 15）

```
[run_stage] OK stage=arm_segmentation elapsed=70.5s peak_vram_gb=6.89
```

产出（官方 processor 自己写的）：`segmentation_processor/{masks_arm.npy, video_masks_arm.mkv, video_sam_arm.mkv}`

**逐帧统计（`viz/arm_mask_stats.json`）**

| 指标 | 值 |
|---|---|
| 帧数 | 117（与视频严格一致） |
| 检出帧 / 空帧 | **117 / 0** |
| 平均覆盖率 | **5.32 %** |
| 最大覆盖率 | 10.85 % |

**这是本阶段最重要的一个正面结果**：SAM3 用文本提示 `"person"`，在**渲染出来的 MANO 假手 + 手臂**上分割几乎完美（见 `media/arm_mask_contact_sheet.jpg`：上=原图、中=二值 mask、下=红色叠加）。两个值得记下来的细节：

- 手臂从画面四边进入时，mask 沿手臂延伸，**没有在图像边界处断掉**；
- **第 87 帧手正握着绿色瓶子，mask 只覆盖手，没有把瓶子一起吞掉** —— 这正是后续 inpainting 需要的"只擦手、留物体"的前提。

也就是说：**"训练在真实人手的分割模型认不出仿真手"这个担心，对 SAM3 不成立**（至少对这只渲染手不成立）。

## D. `hand` 阶段：仍未跑（唯一剩下的软件阻塞）

现在还差 AnyHand/WiLoR 的权重与依赖：
- WiLoR 权重 `wilor_final.ckpt`（2.56 GB）+ `detector.pt` 已在 Windows 侧下载完成，尚未上传；
- WiLoR 的依赖（`ultralytics==8.1.34`、`xtcocotools`、`yacs`、`pytorch-lightning`、`hydra-core` 等）需要同样走"Windows 抓 wheel → 离线装"。
- `hand_backend: anyhand` 不可用（缺包），要用 `hand_backend=wilor`。

## E. 本轮新增/更新的文件

| 文件 | 说明 |
|---|---|
| `environments/compat/include/stdatomic.h` | gcc 4.8.5 的 C11 头 shim（triton 只需要 include 通过） |
| `scripts/ego2robot/viz_arm_mask.py` | SAM3 mask 的统计 + 叠加视频 + 三联对比图 |
| `docs/phase2_report/media/arm_mask_*` | 本轮的可视化证据 |
| `docs/stage_arm_seg4.log` | `arm_segmentation` 完整运行日志 |

## F. 复现命令（本轮）

```bash
cd /scratch2/lijh/Human2Robot
NV=environments/ego2robot/lib/python3.12/site-packages/nvidia/cuda_runtime
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0
export PATH=/scratch2/lijh/Human2Robot/environments/bin:$PATH
export CPATH=$PWD/environments/compat/include:$PWD/$NV/include

environments/ego2robot/bin/python scripts/ego2robot/run_stage.py \
    --stage arm_segmentation \
    --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34

environments/ego2robot/bin/python scripts/ego2robot/viz_arm_mask.py \
    --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34
```

> 注意：`CPATH` 里的 `stdatomic.h` shim 和 `nvidia/cuda_runtime/include` 是 **triton 能起来的前提**，漏了任意一个都会在 SAM3 加载之后崩掉。

---

# 附二：2026-12-07 续作（`hand` 阶段首次跑通）

`arm_segmentation` 通了之后，剩下唯一阻塞就是 `hand`。今天把它跑起来了，**并且得到了一个很明确的、不太好的结论**。

## A. 为什么只能走 WiLoR

`hand_backend: anyhand` 这条路确认走不通：AnyHand 仓库里没有可安装的 `anyhand` 包，
`HaMeR/`、`WiLoR/` 都是**未拉取的子模块空目录**（`prepare_wilor.sh` 才去 clone）。
所以改用官方支持的另一个后端 `hand_backend=wilor`，它直接调 `WiLoRWrapper`。

## B. 权重与依赖（全部离线中继）

| 文件 | 大小 | 校验 |
|---|---|---|
| `wilor_final.ckpt` | 2,564,989,533 B | sha256 `3e97aafc7dd08d88…`，与本地一致 |
| `detector.pt` | 53,582,271 B | — |

依赖仍走"Windows 抓 wheel → scp → `pip install --no-index`"：`ultralytics==8.1.34`、`pytorch-lightning`、`torchmetrics`、`yacs`、`pyrender`、`pyglet`、`freetype-py`、`webdataset`、`pyrootutils`、`submitit`、`colorlog`、`termcolor`、`requests`、`urllib3`、`charset-normalizer`、`py-cpuinfo`、`dill`。

路上又修了两个**兼容性坑**（都不是改模型）：

1. **`torch.load` 默认值变了**：torch ≥ 2.6 默认 `weights_only=True`，而 ultralytics 8.1.34 调 `torch.load` 时不传这个参数，于是加载 `detector.pt` 直接抛
   `UnpicklingError: … PoseModel was not an allowed global`。
   解决：在**自己的驱动脚本** `run_stage.py` 里把 `torch.load` 的默认参数补成 `weights_only=False`（只对本地可信 checkpoint 生效，不全局改 torch，也不动上游代码）。
2. **`dill` 缺失**：`wilor_final.ckpt` 里 pickle 了 hydra 配置，需要 `dill` 才能反序列化。

## C. 结果：能跑，但对这只渲染手**基本不可用**

```
[run_stage] OK stage=hand elapsed=26.4s peak_vram_gb=2.81
[hand] left: 23/117 = 20% < 30%, marking as undetected
```

逐帧统计（slot 15，右手为主动手）：

| 项 | 实测 |
|---|---|
| 右手检出 | **60 / 117 = 51.3 %** |
| 左手检出 | 原始 23/117 = 20 %，低于官方 30 % 阈值 → 被标记为 **undetected**（0 %） |
| 产出 | `hand_processor/{hand_data_left.npz, hand_data_right.npz, video_hand_overlay.mp4}` |

`video_hand_overlay.mp4` 里能看到（见 `media/hand_overlay_sheet.jpg`，绿色为右手骨架）：
检出时骨架大致落在手上但**有明显偏移**；手去抓瓶子的那几帧（约 80/100 帧）**直接漏检**。

## D. Geometry-assisted 诊断（只做评估，未参与推理）

RGB-only 结果已经落盘后，再用 LIBERO-Ego 自带的手部/相机标注做**事后比对**
（`scripts/ego2robot/diag_hand_vs_gt.py`，输出到独立目录 `asserts_diag/`）。
先把标注投影本身做了可信性检查：GT 相机系 z 中位数 **0.488 m**、**93.5 %** 关节投影落在画面内 —— 说明投影链路是对的。

| 指标（右手，60 个可比帧） | 值 |
|---|---|
| 2D 质心误差 | 中位 **116.8 px**，均值 125.7，p90 246.6（图像仅 640×480） |
| bbox 对角线比（WiLoR / GT） | 中位 **0.232**（预测的手只有真值的约 1/4.3 大） |
| 深度尺度比（WiLoR / GT） | 中位 **97.4×**（48 – 123×；GT 手距相机约 0.49 m） |

两个比值互相不一致（一个 4.3×、一个 97×），说明这不是简单的"整体缩放"错，而是**重建本身不自洽**。
结论：**WiLoR 对渲染 MANO 手给出的三维手位姿在绝对尺度和位置上都不能用**，直接喂给后面的 retargeting 会得到完全错误的夹爪轨迹。

## E. 问题定性（按 prompt §11 的四类）

| 类别 | 是否 |
|---|---|
| 环境问题 | ❌ 不是。环境已 4/4 通过，SAM3 与 DA3 都正常 |
| 数据格式问题 | ❌ 不是。输入是标准 640×480/25fps RGB，内参来自官方 `depth_pose` |
| **模型泛化问题** | ✅ **是**。WiLoR 训练于真实人手，对渲染的 MANO 手检出率 51%、尺度错两个数量级 |
| 方法本身限制 | 🟡 部分。Ego2Robot 假设输入是真实人手视频；LIBERO-Ego 是合成手，这属于**域不匹配** |

**注意这和 SAM3 的对比很有意思**：同一个渲染手上，
- SAM3（文本提示 + 视频传播）**117/117 帧全部检出**，且不吞物体；
- WiLoR（真实人手训练的检测器 + MANO 回归）只有 **51%**，且尺度错两个量级。
说明"合成手能不能被识别"要看具体模型：**分割类模型泛化得住，回归类模型不行**。

## F. 下一步建议（按性价比）

1. **不要急着调 WiLoR 参数**。51% + 97× 尺度错不是阈值问题，调 `hand_det_thresh` 救不回来。
2. **走 geometry-assisted 上界实验**：用 HDF5 的手部/相机标注替代 `hand` 阶段，把 `action → smoothing → arm_segmentation → hand_inpaint → robot_inpaint` 这条链**先跑通**，验证后半段（重定向 + 手臂擦除 + 机器人合成）是否 work。这是**独立配置 + 独立输出目录**的诊断实验，不混进 RGB-only 结果。
3. **RGB-only 侧的两条可行路线**：
   - 用 SAM3 的 **mask** 而不是 WiLoR 的 3D：从手臂 mask 的时序形变推断夹爪轨迹（弱语义、但几何稳定）；
   - 或在渲染 MANO 手上**微调**一个手部回归器（需要合成数据增强，属于"训练"，本阶段明确不做）。
4. 若坚持原始 pipeline，需要确认 Ego2Robot 作者在 EgoDex/ViTRA（也是 VR 追踪、渲染手）上的 hand 阶段是否本来就依赖数据集自带的手部标注 —— 如果是，那**"raw video + 合成手"这个组合可能本来就不在他们的设计范围内**，我们的失败是方法边界，不是实现错误。

## G. 本轮新增文件

| 文件 | 说明 |
|---|---|
| `scripts/ego2robot/viz_hand.py` | 读取 hand_processor 输出做统计 + 抽取 overlay 视频 |
| `scripts/ego2robot/diag_hand_vs_gt.py` | geometry-assisted 诊断（GT 投影 vs WiLoR，独立目录） |
| `scripts/ego2robot/run_stage.py` | 增加 `torch.load(weights_only=False)` 兼容补丁（含原因注释） |
| `docs/phase2_report/media/hand_overlay_sheet.jpg` | 检出/漏检的可视化证据 |
| `docs/phase2_report/media/hand_diag_right.json` | 诊断逐帧明细 |
| `docs/stage_hand_wilor4.log` | `hand` 阶段完整日志 |

## H. 复现命令（本轮）

```bash
cd /scratch2/lijh/Human2Robot
NV=environments/ego2robot/lib/python3.12/site-packages/nvidia/cuda_runtime
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0
export PATH=$PWD/environments/bin:$PATH
export CPATH=$PWD/environments/compat/include:$PWD/$NV/include

# hand 阶段（WiLoR 后端）
environments/ego2robot/bin/python scripts/ego2robot/run_stage.py --stage hand \
    --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34 \
    --set hand_backend=wilor hand_det_thresh=0.3

# 统计 + 可视化（模型环境）
environments/ego2robot/bin/python scripts/ego2robot/viz_hand.py \
    --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34

# geometry-assisted 诊断（只需要 h5py/numpy，用项目 .venv 即可）
.venv/bin/python scripts/ego2robot/diag_hand_vs_gt.py \
    --demo-dir outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34 \
    --episode-id libero_object/task02/demo_34 --side right
```

## I. 同晚续推：`action` / `smoothing` 也通了，卡在 `hand_inpaint`

`hand` 跑完之后把后两个纯 CPU 阶段也跑了，**都成功**：

| 阶段 | 结果 | 耗时 | 产出 |
|---|---|---|---|
| `action` | ✅ | **0.9 s** | `action_processor/{actions_left_shoulders.npz, actions_right_shoulders.npz, video_action_overlay.mp4}` |
| `smoothing` | ✅ | **2.2 s** | `smoothing_processor/{smoothed_actions_left_shoulders.npz, smoothed_actions_right_shoulders.npz, video_smoothing_overlay.mp4}` |
| `hand_inpaint` | ❌ | — | `FileNotFoundError: …/ProPainter/weights/raft-things.pth` |

**整条链现在的真实状态（slot 15）**

```
depth_pose        ✅ 10 s
hand (WiLoR)      ⚠️ 26 s   右手 51% / 左手 0%（低于阈值）
action            ✅ 0.9 s
smoothing         ✅ 2.2 s
arm_segmentation  ✅ 70.5 s 117/117 帧
hand_inpaint      ❌ 缺 ProPainter 权重（raft-things.pth / recurrent_flow_completion.pth / ProPainter.pth）
robot_inpaint     ⛔ 未尝试（依赖上一步）
```

**ProPainter 权重为什么还是没拿到**：官方 README 指向 Google Drive 的一个打包链接。我按那个 file id 用 `gdown` 下了一个 67 MB 的包，解开一看是 **DAVIS 评测用的 dataset_masks**，不是权重——说明我拿错了 Drive 文件（README 里权重和评测资源是两个不同链接，我选错了）。
所以 `hand_inpaint` 的阻塞是**权重分发改到网盘、我选错了文件**，不是网络问题；下次拿到正确链接（或百度盘）后，把三个 `.pth` 放进 `third_party/ProPainter/weights/` 即可继续。

**另外要强调的是**：即使 `hand_inpaint` / `robot_inpaint` 跑通，按 §D 的诊断（手部检出 51%、深度尺度错 ~97×），`robot_inpaint` 拿到的 retargeting 轨迹本身是不可信的。所以**先把 `hand` 的问题解决，比让最后两步"能跑出视频"更有意义**——否则只会得到一个"形式上有视频、交互完全错位"的结果，属于典型的假成功。

## J. 全流程首次跑通：`hand_inpaint` + `robot_inpaint` ✅（pipeline success）

拿到正确的 ProPainter 权重后（HF 镜像 `camenduru/ProPainter`，见下），最后两个阶段也跑通了 ——
**这是 Ego2Robot 在 LIBERO-Ego 上第一次端到端跑完**。

| 阶段 | 结果 | 耗时 | 峰值显存 |
|---|---|---|---|
| `hand_inpaint` | ✅ | **36.1 s** | 7.14 GB |
| `robot_inpaint` | ✅ | **39.2 s** | — (MuJoCo, CPU/EGL) |

产出：
- `inpaint_processor/video_human_inpaint.mp4` —— **擦除人手后的背景视频**
- `video_overlay_Panda_shoulders.mp4` —— 合成后的机器人视频（117 帧）
- `video_overlay_masks_Panda_shoulders.npz`、`training_data_Panda_shoulders.npz`

**ProPainter 权重的正确来源**（之前找错的重点记录）：
官方 README 里那个 Google Drive 链接指向的是 DAVIS `dataset_masks`，不是权重。
实际可用的是 HuggingFace 镜像 **`camenduru/ProPainter`**，里面有正好三个文件：
`ProPainter.pth` (150.5 MB)、`raft-things.pth` (20.1 MB)、`recurrent_flow_completion.pth` (19.4 MB)。
放到 `third_party/ProPainter/weights/` 即可。

## K. 三级成功状态的判定（prompt §8）

| 状态 | 结论 | 依据 |
|---|---|---|
| **1. Pipeline success** | ✅ **达成** | 全部 7 个阶段跑完并生成 117 帧可解码视频 |
| **2. Visual success** | ❌ **未达成** | 见 `media/final_compare_sheet.jpg`：第 3 行（合成结果）**几乎看不到机器人** |
| **3. Interaction consistency** | ❌ **未达成** | 机器人根本没落到桌面上，谈不上接触 |

### 图像证据说明了什么（三行对比图）

`media/final_compare_sheet.jpg` 每一行是同一帧，**上=原始人类视频，中=擦除人手后，下=合成机器人视频**：

- **中行（hand_inpaint）质量意外地好**：手和手臂被干净擦除，桌面纹理、篮子、瓶子、阴影都保留；
  ProPainter 在这个"仿真场景 + 大面积手臂"的输入上没有出现明显涂抹或拖影。
- **下行（robot_inpaint）几乎没有机器人**：只在第 3、4 列画面上方能看到几个**极小的白色像素点**。

这几个白点正好印证了 §D 的诊断：WiLoR 把手的深度算成了 **~97 倍于真值**（GT 手距相机 0.49 m → WiLoR 给出 ~48 m）。
Retargeting 用的是这个错误位置，于是 Panda 被渲染到了**离相机几十米之外**，在 640×480 里只剩下几个像素。
日志也对得上：

```
[RobotInpaint] Frame summary: 21/117 valid (96 invalid: 96 tracking, 0 overlap) valid_rate=17.9%
```

117 帧里只有 21 帧勉强"有效"，96 帧因为跟踪不可信被丢弃。

### 所以结论是

> **环境问题已经完全排除**（7 个阶段全部跑得起来，模型权重全部到位）；
> **失败点单一且明确**：`hand` 阶段对渲染 MANO 手的三维重建不可用，误差一路传导到最后，
> 把一个本该"人变机器人"的任务变成了"人手被擦掉、机器人在画面外"。

只把 `hand` 换掉（用 LIBERO-Ego 的标注做 geometry-assisted 上界实验）就能立刻验证后面 4 个阶段本身是否正常 ——
这是下一步最该做的事，而不是继续调 WiLoR 阈值。

## L. 本轮追加文件

| 文件 | 说明 |
|---|---|
| `docs/phase2_report/media/final_compare_sheet.jpg` | **原图 / 擦除人手 / 合成机器人** 三行对比（本阶段最关键的证据图） |
| `docs/phase2_report/media/robot_overlay_Panda.mp4` | 合成的机器人视频（117 帧） |
| `docs/stage_robot_inpaint2.log` | `robot_inpaint` 完整日志（含 valid_rate） |

## M. 三条视频端到端跑通（不只 slot 15）

slot 15 通了之后，用同一个脚本 `scripts/ego2robot/run_full_chain.sh <slot> <episode>` 把 **slot 13、14** 也整条链跑完了（每条约 3 分钟）。

| slot | episode | 帧数 | 右手检出 | 左手检出 | SAM3 手臂 | robot_inpaint 有效率 |
|---|---|---|---|---|---|---|
| 15 | `libero_object/task02/demo_34` | 117 | **60 (51.3 %)** | 0 %（原始 20 %） | **117/117** (5.32 %) | **21 (17.9 %)** |
| 13 | `libero_object/task02/demo_23` | 121 | **47 (38.8 %)**（另有 10 帧被抖动过滤丢弃） | 0 %（原始 22 %） | **121/121** (6.40 %) | **26 (21.5 %)** |
| 14 | `libero_object/task00/demo_08` | 136 | **85 (62.5 %)** | 0 % | 93/136 (68.4 %, 3.77 %) | **17 (12.5 %)** |

各阶段耗时（3 条基本一致）：

| 阶段 | 耗时 | 峰值显存 |
|---|---|---|
| `depth_pose` | 8.6 – 9.0 s | 6.05 – 6.18 GB |
| `hand` (WiLoR) | 24.8 – 25.4 s | 2.81 GB |
| `action` | 0.9 – 1.0 s | — |
| `smoothing` | 2.3 – 2.6 s | — |
| `arm_segmentation` (SAM3) | 47.9 – 50.2 s | 6.92 – 7.03 GB |
| `hand_inpaint` (ProPainter) | 37.5 – 41.5 s | 7.16 – 7.24 GB |
| `robot_inpaint` (MuJoCo/Panda) | 40.9 – 43.7 s | — |
| **合计** | **约 2.5 – 3 min / 条** | 单卡 A40，峰值 < 7.3 GB |

**三条视频的结论完全一致**：

1. **SAM3 分割稳定**：15/13 两条 100 % 帧都有手臂 mask；14 号 68 %（该条"手部频繁出画"，画面里确实常没有手臂）。
2. **WiLoR 右手检出 38 – 62 %，左手始终 0 %**：左手原始命中率都在 20–22 %，低于官方 30 % 门限被清零。LIBERO-Ego 这三条都是右手任务，左手不出现在画面里，所以"左手 0 %"部分是合理的；但右手只有 38–62 % 说明漏检是系统性的。
3. **`robot_inpaint` 有效率 12.5 – 21.5 %**：与右手检出率同量级（还要再被"跟踪可信度"过滤一次）。三条都生成了可解码视频，但**机器人都没有落到桌面上**。

所以这不是单条视频的偶然失败，而是**可复现的系统性现象**：`hand` 阶段对渲染 MANO 手的重建不可用 → 轨迹错误 → 机器人渲染到画面外。

