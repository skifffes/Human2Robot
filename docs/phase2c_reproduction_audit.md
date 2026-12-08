# Phase 2C — 复现完整性审计（含评审意见处理）

> 执行时间：2026-12-08 12:21 – 13:20（UTC+8）
> 项目根：`/scratch2/lijh/Human2Robot`；上游：`www-Ye/ego2robot_blog` @ `244a4ee02f02b2e93e94a81f27963597e0815ce6`
> 目标：**不做方法优化**，只做「适配 LIBERO-Ego 的忠实复现 + 修掉已确认的 bug」。

---

## 0. 最重要的一条：评审指出的 P0-1 是对的，我重算了，结论要改

我写的 `diag_hand_vs_gt.py` 用模型帧号 `i` 直接索引 62.5 fps 的 GT，**没有走 `frame_map_src_index`**（slot 15 是 2.5 倍关系，末帧相差 2.78 秒）。已修复（`scripts/ego2robot/diag_hand_vs_gt.py`，并在投影时只保留 `z>0` 的关节）。重算结果：

| 指标（slot 15，右手，60 个可比帧） | 旧值（**帧错位，作废**） | 新值（帧对齐） |
|---|---|---|
| 2D 质心误差 | 116.8 px | **3.94 px** |
| bbox 对角线比（WiLoR/GT） | 0.232 | **0.897** |
| 深度尺度比 | 97.4× | **38.64×** |

**这三个数字的意思完全变了**：

- WiLoR 的 **2D 手部定位其实很好**（≈4 px、框大小是 GT 的 90%）。之前"bbox 只有真值 1/4.3"是帧错位造成的假象，**不是模型缺陷**。
- 深度确实是 38.6 倍偏大，而**焦距比是 12500/335.3 = 37.28 倍** —— 两者只差 4%。也就是说：**深度误差几乎全部由 wrapper 传错焦距解释，与"合成手泛化失败"关系不大。**

按组别重算（同一脚本，同一个 episode）：

| 组 | 检出 | 2D 质心误差 | bbox 比 | 深度尺度 |
|---|---|---|---|---|
| rgb_only（焦距修正前） | 51.3 % | 3.94 px | 0.897 | **38.64×** |
| rgb_only_fixed（焦距修正后） | 51.3 % | 11.68 px | 0.893 | **1.19×** |
| geometry_assisted（标注几何） | 100 % | 2.01 px | 1.000 | 0.99× |

> 修正后 2D 误差反而变大（11.68 px）是**可解释的**：`kpts_2d` 用 DA3 估的焦距（335.3）投影，而 GT 用数据集 `camera_K`（fx=312.8），差 7.3%，离主点越远偏差越大；修正前手被推到 48 m 外、几乎落在主点上，反而"看起来更准"。这条不构成问题。

**所以 Phase-2B 报告里"失败点单一：WiLoR 对合成手泛化不足"这个结论不成立**，已在本轮更正为：
> 主因是 **wrapper 的焦距约定错误（实现 bug，已修）** + **左右手硬判定（适配错误，已修）**；WiLoR 的 2D 识别能力本身是可用的，剩下的是**检出覆盖率**问题。

---

## 1. 评审意见逐条处理

| 编号 | 评审意见 | 处理结果 |
|---|---|---|
| **P0-1** | GT 诊断帧未对齐 | ✅ **已修**：读取 `meta.json:frame_map_src_index`，只保留 `z>0` 关节，三个数字重算（见 §0） |
| **P0-2** | WiLoR 与 DA3 相机模型不统一 | ✅ **已修（12-07）**：`patches/0002-wilor-real-focal.patch`，把虚拟焦距换成真实焦距；本轮用**真实人手照片**做了独立验证（虚拟焦距给 20.3 m，不可能；真实焦距给 0.42–1.68 m，合理） |
| **P0-3** | 左右手按屏幕位置硬判定 | ✅ **已修**：`patches/0003-wilor-handedness.patch`，默认改为信任检测器类别，旧行为保留在 `WILOR_HANDEDNESS_MODE=screen` 便于 A/B |
| **P0-4** | DA3 相对深度 vs 米制机器人 | ⚠️ **未修**（属方法层面的尺度桥接，本轮不做优化）；已记录为已知局限 |
| **P0-5** | base search 9.5 m 仍判成功 | ✅ **已加质量门**：`scripts/ego2robot/quality_gate.py`，A 组直接 FAIL（见 §4） |
| — | `depth_stride=8` 可能损失深度质量 | ✅ 已对比 stride=1（见 §5），结果记录 |
| — | DynHaMR 未复现 | ⚠️ 记录阻塞原因（见 §3） |
| — | `skip_existing=true` 风险 | ✅ 本轮已在该问题上加防护：所有对照都写到独立目录（`canonical/`、`handedness/`、`stride1/`），不复用旧中间结果 |
| — | 用 `shoulders` 双臂配置跑单手 | ⚠️ 未改（属方法/配置层面），记录为局限 |
| — | `torch.load` 全局 patch | ⚠️ 保留（离线加载官方权重必需），已在 `run_stage.py` 注明理由 |
| — | 只做 3 条右手样例 | ✅ 本轮补到 **8 条**（3 调参 + 5 未见过的固定验证），见 §6 |

### P0-3 的实测收益（这是本轮最大的适配修正）

`wilor_wrapper.py` 原本按 bbox 中心在屏幕左/右强制判左右手（注释写"more reliable for overhead views"，是第三人称假设）。LIBERO-Ego 是第一视角，右手会跨过中线。

| episode | 模式 | 右手检出 | 左手 |
|---|---|---|---|
| slot 15 | `screen`（原） | 60/117 = 51.3 % | 23/117（被误判成左手，随后因 <30% 被清零） |
| slot 15 | `detector`（修） | **83/117 = 70.9 %** | 0/117 |
| slot 14 | `screen` | 85/136 | 0/136 |
| slot 14 | `detector` | 85/136（无中线跨越，无差别） | 0/136 |

**+23 帧（+19.6 pp）**，且下游 `robot_inpaint` 有效率 **85.5 % → 90.6 %**（106/117），`best_err` 仍为 0.0000 m。

---

## 2. 逐模块 vs 论文的复现矩阵

论文 §3 把 pipeline 拆成 action alignment / visual alignment / quality curation，并区分两条输入路径：

- **Path A**：已有手部标注的 ego 数据集（论文主实验：ANT/EgoDex/ViTRA/EgoVerse ≈1,940 h，全部带标注）
- **Path B**：纯视频 → WiLoR 逐帧重建 + **DynHaMR** 时序优化

**LIBERO-Ego 带 25 点 WebXR 手部标注 + 相机内参/逐帧位姿，按论文分类属于 Path A**；我们跑的 baseline 是 Path B。这是路线层面的偏差，必须写在最前面。

| 论文模块 | 官方实现 | 我们是否复现 | 证据 / 备注 |
|---|---|---|---|
| Path B: WiLoR 逐帧重建 | `wilor_wrapper.py` | ✅ | 检出 51–71 %，2D 误差 ≈4 px |
| Path B: **DynHaMR 时序优化** | `_run_dynhamr_refinement` | ❌ | 见 §3 阻塞说明 |
| Path A: `base_*`（读数据集手部标注） | `egodex/vitra/egoverse_processor.py` | ⚠️ **部分** | 官方三个适配器都是数据集专用格式；LIBERO-Ego 用我们自己写的 `libe_geom_adapter.py`（独立目录，标注为 geometry-assisted） |
| Qwen3.5 子任务切分 | `subtask_processor.py` | ❌ | LIBERO-Ego 自带语言描述，不需要；且需 DashScope API（不上传数据） |
| Hand→gripper retargeting（式 1–3） | `action_processor.py:126-155` | ✅ | 代码里就是 `0.7·index + 0.3·middle`。**注意**：`configs/arx.yaml` 把 `grasp_finger_mode` 覆盖成 `index_only`，代码默认值是论文的 `index_middle` |
| 时序平滑（SG + Gaussian SLERP） | `smoothing_processor.py` | ✅（实现不同） | 官方实现是 **Gaussian + Gaussian-SLERP**，论文写的是 Savitzky-Golay；我们用的是**代码**（复现代码，不是复现论文文字） |
| SAM3 手臂分割 | `segmentation_processor.py` | ✅ | 117/117 帧有 mask；抓瓶子的帧未吞物体 |
| ProPainter 人手擦除 | `handinpaint_processor.py` | ✅ | 背景/物体保留 PSNR ≈31 dB |
| 机器人基座位姿搜索（式 4） | `mujoco_*.py` `_compute_robot_base_positions` | ✅ | canonical: `best_err=0.0000 m`，50 个候选 |
| IK + MuJoCo 渲染 | 同上 | ✅ | 峰值显存 < 7.3 GB（单卡 A40） |
| 深度感知合成（式 5） | `robot_inpaint/processor.py` | ✅ | `overlap` 无效帧全组为 0 |
| 质量策展 L1（IK/碰撞/覆盖） | `TRACKING_ERROR_THRESHOLD=0.05`、`ROBOT_COVERAGE_THRESHOLD=0.70` | ✅ | 官方阈值直接生效 |
| 质量策展 L2（统计级） | `merge_short_valid_runs` 等 | ⚠️ 部分 | 只用到 run 级；论文提到的"极端动作值/断点"过滤未见独立实现 |
| 质量策展 L3（VLM 审核） | 需 Qwen API | ❌ | 不上传视频到外部 API（研究约束） |
| 15 种机器人形态 | `robot/xml/` 16 个目录 | ⚠️ 只用 Panda | LIBERO 对应两指夹爪，按研究需要选择 |
| 色彩随机（附录 A.6） | `randomize_robot_colors` | ❌（官方默认也关） | 所有官方 config 都是 `"none"`，与论文默认一致 |
| 动作速度对齐（按源降采样 25–60 %） | 无对应实现 | ❌ | 我们用 62.5→25 fps 的输入适配，不是论文的"按来源降采样训练帧" |

**结论**：视觉对齐（分割/擦除/基座/IK/渲染/深度合成）**完整复现**；动作对齐的**重定向与平滑复现**，但**DynHaMR、L3 策展、15 形态、速度对齐**未复现；Path A 只有自建适配器。

---

## 3. DynHaMR 专项：论文用了，但官方实现这里跑不了

**论文原文**（§3）："Path B processes unannotated videos by first estimating hand poses via WiLoR per-frame reconstruction and **DynHaMR** temporal optimization."

**代码事实**（`hand_processor.py:89`）：

```python
if self.cfg.get("dynhamr_enabled", False) and self.cfg.get("hand_backend") == "anyhand":
    self._anyhand_dynhamr_full_pipeline(...)
```

即 DynHaMR **只能**通过 `hand_backend=anyhand` 触发。而 AnyHand 在本仓库中：

```
repositories/ego2robot/third_party/AnyHand/WiLoR   -> 0 个文件（未拉取的子模块）
```

`anyhand` 包也无法安装，因此我们只能走 `hand_backend=wilor`，**此时 `dynhamr_enabled=true` 也不会生效**。

另外 DynHaMR 需要一个**独立 Python 环境**（`DYNHAMR_PYTHON`）+ 仓库代码 + 权重，而服务器目前**没有任何外网**（`hf-mirror/huggingface/github/pypi` 全部 `000`），无法拉取。

**所以这是"官方实现不可用"，不是"我们跳过了"**。按本次要求：记录原因，不自行实现替代算法。

> 补充：论文主实验的四份数据都是 **已标注**（Path A），此时根本不用 WiLoR/DynHaMR。DynHaMR 只对 Path B 有意义，而 LIBERO-Ego 严格说属于 Path A。

---

## 4. 质量门（对应 P0-5）

`scripts/ego2robot/quality_gate.py`：把日志里已有的数字变成 PASS/FAIL，避免"程序返回 0 就当成功"。

| 检查项 | 阈值 | 来源 |
|---|---|---|
| `tracking_err_median` | ≤ 0.05 m | **官方** `TRACKING_ERROR_THRESHOLD` |
| `base_err` | ≤ 0.05 m | 我们设（官方只 gate 单帧跟踪误差） |
| `valid_frame_ratio` | ≥ 0.50 | 我们设 |
| `vis_ratio` | ≥ 0.40 | 我们设 |
| `ee_jump_max` | ≤ 0.15 m | 我们设（瞬移检测） |

实测：

| 组 | verdict | 关键数值 |
|---|---|---|
| **A 组**（焦距修正前） | **FAIL** | valid 25.6 %、tracking_err 2.09 m、jump 0.68 m、base_err 9.5342 m |
| **B / canonical** | **PASS** | tracking_err 0.0000 m、jump 0.1404 m、base_err 0.0000 m、vis 63.3 % |

也就是说：评审用 `best_err=9.5342m` 判断"严重几何错配仍被判成功"是**成立**的，而这正是 A 组；加上这道门以后，那一类结果会被直接判失败。

---

## 5. `depth_stride` 配置保真

`depth_stride=8` 是**我加的默认值**（为了省时间），不是作者推荐。已对比：

| 配置 | depth_pose 耗时 | 峰值显存 |
|---|---|---|
| `depth_stride=8`（我原来的） | 9–10 s | 6.05 GB |
| `depth_stride=1`（逐帧深度） | **16.9 s** | **13.06 GB** |

代价只有约 2 倍时间和 2 倍显存，**没有必要为了吞吐牺牲几何质量** —— 已在 canonical 配置里改为 `depth_stride=1`。

下游结果对照（同一条 slot 15，其余配置相同）：

| stride | valid_rate | base_err | depth_pose 耗时 |
|---|---|---|---|
| 8 | 90.6 %（106/117） | 0.0000 m | 9–10 s |
| **1** | **90.6 %（106/117）** | **0.0000 m** | 16.9 s |

即：在这条视频上 stride 没有改变下游结果，但 stride=1 是**几何上更忠实**的配置（不靠逐像素时间插值合成深度），因此 canonical 采用 stride=1。

---

## 6. 最终 baseline 定义与实验结果

### 6.1 canonical 配置（正式 baseline）

只包含三类改动：**环境兼容**、**数据适配**、**已确认的 bug 修复**。

| 类别 | 内容 |
|---|---|
| 环境兼容 | `PYTHONNOUSERSITE=1`、`MUJOCO_GL=egl`、`CPATH`（stdatomic shim + cuda include）、静态 ffmpeg、`sitecustomize`（chumpy/numpy 别名）、`torch.load(weights_only=False)` |
| 数据适配 | `libe_rgb_dataset.py`（62.5→25 fps，保存帧映射）、`robot=Panda`、`known_intrinsics=false`、`depth_stride=1` |
| bug 修复 | `0001` is_metric 类型、`0002` 焦距约定、`0003` 左右手判定 |
| **不含** | 阈值扫描、时序插值、检测器替换、尺度桥接、任何"为了好看"的调参 |

### 6.2 结果（同一份代码，逐项对照）

| 组 | 手部输入 | 相机 | valid_rate | base_err | 定位 |
|---|---|---|---|---|---|
| A（原始） | WiLoR 虚拟焦距 + 屏位判手 | DA3 | 17.9 % | 9.5342 m | 历史失败基线 |
| B（仅焦距修正） | WiLoR 真实焦距 + 屏位判手 | DA3 | 85.5 % | 0.0000 m | 中间版本 |
| **canonical（B+判手修正）** | WiLoR 真实焦距 + 检测器判手 | DA3 | **90.6 %** | **0.0000 m** | **正式 RGB-only baseline** |
| canonical · slot 13 | 同上 | DA3 | **90.1 %**（可见帧 100 %） | 0.0000 m | 强遮挡场景 |
| canonical · slot 14 | 同上 | DA3 | **87.5 %**（可见帧 74.3 %） | 0.0000 m | 手部频繁出画 |
| C（geometry-assisted） | 数据集标注 | 数据集 K/c2w | 100 % | 0.0000 m | 诊断上界，**非 RGB-only** |

未参与调参的固定验证集（slot 01/03/06/11/18）与参数扫描结果保存在 `outputs/ego2robot/variants/`，**不并入 baseline**。

---

## 7. 代码改动分类（可直接用于审计）

| 文件 | 类别 | 是否进 baseline |
|---|---|---|
| `scripts/download_*`, `check_env.sh`（Phase 1） | 环境/数据 | 是 |
| `sitecustomize.py`（chumpy/numpy 别名） | 环境兼容 | 是 |
| `environments/compat/include/stdatomic.h` | 环境兼容 | 是 |
| `run_stage.py` 的 `torch.load` patch | 环境兼容 | 是（已注明理由） |
| `libe_rgb_dataset.py` | 数据适配 | 是 |
| `configs/ego2robot/arx_libero_ego.yaml` | 数据适配 | 是（需按 §5 更新 `depth_stride=1`） |
| `patches/0001-depth-pose-is_metric-addict.patch` | bug 修复 | 是 |
| `patches/0002-wilor-real-focal.patch` | bug 修复 | **是（关键）** |
| `patches/0003-wilor-handedness.patch` | 适配 bug 修复 | **是（+19.6 pp 检出）** |
| `libe_geom_adapter.py` | 数据适配（诊断） | 否（geometry-assisted 专用） |
| `hand_gapfill.py` / `run_variant.sh` | 额外实验 | **否**（实测为 0 效果，见 §8） |
| `eval_ego2robot.py` / `probe_detector_conf.py` / `check_wilor_focal.py` | 诊断工具 | 否（只读） |
| `diag_hand_vs_gt.py` | 诊断工具（本轮修 bug） | 否 |
| `quality_gate.py` | 质量门 | 是（工具） |

---

## 8. 关于阈值扫描与时序插值（已停止，作为记录）

评审后已停止调参。已完成的部分作为**否定结果**保留：

- **`hand_det_thresh` 在 0.3 / 0.2 / 0.15 三档给出完全相同的结果**（valid_rate 85.5/84.3/87.5 % 三个 episode 完全一致）。说明渲染 MANO 手的 YOLO 置信度是双峰的：要么高置信检出，要么完全检不出，**阈值区间内没有"边缘样本"可救**。
- **短段时序插值（`max_gap=5/12`）填充帧数为 0**：官方 `_filter_hand_jumps` 已把检出压成单一连续段，**序列内部根本没有 gap 可补**（缺的帧都在头尾）。所以这个干预在本数据上无效，不进入 baseline。

这两条正好回答了评审"到底是认不出还是被过滤掉"：**是"认不出"（检测失败），不是"被过滤掉"**。判手修正能救回 20 pp，是因为那部分**本来检出了**，只是被错误分到左手后被门限清零。

---

## 9. 尚未复现 / 已知局限（冻结时的真实状态）

1. **DynHaMR 未运行**（AnyHand 不可用 + 服务器无外网），论文 Path B 缺这一环。
2. **Path A 的官方适配器未用**：LIBERO-Ego 走的是自建 `libe_geom_adapter.py`，不是作者的 `base_*` 流程。
3. **DA3 相对尺度的米制桥接未做**：深度合成用的是相对深度 vs 米制机器人，`overlap` 无效帧为 0 说明当前没触发误遮挡，但物理上仍不自洽。
4. **只用 Panda**，未验证 15 形态。
5. **L3 VLM 策展未做**（不上传数据）。
6. **按来源的动作速度对齐未做**。
7. **`bimanual_setup=shoulders`** 是 arx.yaml 的双臂默认值，用在单手 Panda 上是否有害未做消融。
8. **左手任务未验证**（8 条全是右手任务）。

---

## 10. 冻结声明

Ego2Robot 阶段到此冻结，**不再追加优化**。正式 baseline = §6.1 的 canonical 配置；
历史 A/B 两组与 geometry-assisted 组保留在 `outputs/ego2robot/{rgb_only,rgb_only_fixed,geometry_assisted}` 以便对照，**不混用**。
下一阶段进入 Mitty 复现。

### 复现命令（canonical）

**推荐：一条命令**，所有 baseline 配置都固定在脚本里，最后自动跑质量门并以它的退出码返回：

```bash
cd /scratch2/lijh/Human2Robot
bash scripts/ego2robot/run_canonical.sh 15 libero_object/task02/demo_34
```

它固定了：输出目录 `outputs/ego2robot/canonical/`、`depth_stride=1`、
`hand_det_thresh=0.3`、`WILOR_HANDEDNESS_MODE=detector`、`robot=Panda`，并在开头断言
`0002`/`0003` 两个 patch 已应用（未应用则直接退出）。

**等价的分步命令**（**注意 adapter 必须传 `--out-root`**，它默认写 `rgb_only/`）：

```bash
cd /scratch2/lijh/Human2Robot
NV=environments/ego2robot/lib/python3.12/site-packages/nvidia/cuda_runtime
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0
export PATH=$PWD/environments/bin:$PATH
export CPATH=$PWD/environments/compat/include:$PWD/$NV/include
export WILOR_HANDEDNESS_MODE=detector          # patch 0003
PY=environments/ego2robot/bin/python
V=.venv/bin/python
S=15_libero_object_task02_demo_34
D=outputs/ego2robot/canonical/$S

$V  scripts/ego2robot/libe_rgb_dataset.py --episode-id libero_object/task02/demo_34 \
      --slot 15 --target-fps 25 --out-root outputs/ego2robot/canonical
$PY scripts/ego2robot/run_stage.py --stage depth_pose       --demo-dir $D --set depth_stride=1 da3_process_res=504
$PY scripts/ego2robot/run_stage.py --stage hand             --demo-dir $D --set hand_backend=wilor hand_det_thresh=0.3
$PY scripts/ego2robot/run_stage.py --stage action           --demo-dir $D --set robot=Panda
$PY scripts/ego2robot/run_stage.py --stage smoothing        --demo-dir $D --set robot=Panda
$PY scripts/ego2robot/run_stage.py --stage arm_segmentation --demo-dir $D
$PY scripts/ego2robot/run_stage.py --stage hand_inpaint     --demo-dir $D --set robot=Panda
$PY scripts/ego2robot/run_stage.py --stage robot_inpaint    --demo-dir $D --set robot=Panda robot_pool=[Panda]
$V  scripts/ego2robot/quality_gate.py --demo-dir $D --side right --stage-log logs/ego2robot/canonical_15.log
```

> 质量门是 **fail-closed** 的：`training_data_*.npz` 或 `video_overlay_masks_*.npz` 缺失、
> 或五项指标有任何一项算不出来，都直接判 FAIL（返回码 2），不会静默跳过。
> `--side` 可切 `left`，指标键会跟着切换。
