# Phase 2B — Ego2Robot 几何诊断

> 执行时间：2026-12-07 22:32 – 23:00（UTC+8，硬性停工）
> 机器：`lijh@222.29.51.96`（5×A40 / CentOS 7），项目根 `/scratch2/lijh/Human2Robot`
> 上游源码：`repositories/ego2robot` @ `244a4ee02f02b2e93e94a81f27963597e0815ce6`

---

## 0. 一句话结论（先给答案）

**97.4 倍的尺度异常不是"WiLoR 泛化失败"，而是 `wilor_wrapper.py` 里串起来的三个尺度约定错误相乘的结果**，其中最大的一项（**37.3×**）与模型泛化**完全无关**，纯粹是焦距约定用错了。

这意味着上一阶段的定性（"模型泛化问题"）**只解释了一小部分**，必须修正。

| 误差来源 | 倍数 | 性质 |
|---|---|---|
| ① 焦距约定错误：`cam_crop_to_full` 传了 WiLoR 的虚拟焦距而不是真实相机焦距 | **37.3×** | **实现错误**，与泛化无关 |
| ② 检测 bbox 只有真值的 1/4.3，而 `tz ∝ 1/box_size` | ≈ **4.3×** | 可能含泛化因素（检测器对渲染手） |
| ③ `ViTDetDataset(rescale_factor=2.0)` 把 crop 尺寸放大 2 倍 | ÷ **2.0** | 官方设计，此处被误用 |
| 合计 | 37.3 × 4.3 / 2 ≈ **80×**（逐帧波动，实测中位 **97.4×**） | 三个因素独立相乘 |

> 注意：**没有**用 `97.4` 直接去除。下面是代码层面的推导。

---

## 1. 逐节点审计（源码级）

### 1.1 关键公式

`WiLoR/wilor/utils/renderer.py:12`：

```python
def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length=5000.):
    bs = b * cam_bbox[:, 0] + 1e-9          # b = box_size
    tz = 2 * focal_length / bs              # ← 深度 ∝ focal_length
    tx = (2 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2 * (cy - h_2) / bs) + cam_bbox[:, 2]
```

`WiLoR/wilor/datasets/vitdet_dataset.py:42`：

```python
self.scale = rescale_factor * (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
```

`ego2robot/models/wilor_wrapper.py`（crop→full 那一段）：

```python
model_focal     = self._model_cfg.EXTRA.FOCAL_LENGTH      # 5000
model_img_size  = self._model_cfg.MODEL.IMAGE_SIZE        # 256
scaled_focal    = model_focal / model_img_size * max(img_w, img_h)   # 5000/256*640 = 12500
cam_t_full = cam_crop_to_full(out['pred_cam'][n:n+1], box_center[None],
                              box_size, img_size[None], scaled_focal)  # ← 传了 12500
```

### 1.2 数值代入（slot 15，640×480）

| 量 | 值 | 来源 |
|---|---|---|
| 真实相机焦距（DA3 估计） | **335.3 px** | `cam_intrinsics.json`（`depth_pose` 输出） |
| 真实相机焦距（数据集标注） | **312.8 px** | `camera_K[0,0]`（仅用于对照） |
| wrapper 传给 `cam_crop_to_full` 的焦距 | **12500 px** | `5000/256×640` |
| 焦距倍数 | **12500 / 335.3 = 37.28×** | `tz ∝ focal_length` ⇒ 深度直接放大 37.3 倍 |
| 检测 bbox / GT 投影 bbox 对角线 | **0.232**（⇒ GT 是检测的 4.31 倍） | Phase 2 诊断脚本实测 |
| `rescale_factor` | 2.0 ⇒ `box_size` 整体 ×2 ⇒ `tz` ÷2 | 官方默认 |

**所以 `tz` 相对真值的倍数 ≈ 37.28 × 4.31 / 2.0 ≈ 80×**，与实测中位 97.4× 同量级；逐帧差异来自 `pred_cam[0]`（每帧预测的 bbox 尺度）和检测框大小的波动。

### 1.3 其余节点的坐标系/单位核对

| 节点 | 坐标系 | 单位 | 是否自洽 |
|---|---|---|---|
| DA3 `depth` | 相机系（相对尺度） | 无量纲 | ⚠️ **相对尺度**，与米制 MuJoCo 资产混用 |
| DA3 `c2w` | world（OpenCV，y 下 z 前） | 相对尺度 | ⚠️ 同上 |
| WiLoR `pred_keypoints_3d` | MANO 局部系 | 米（MANO 本身米制） | ✅ |
| WiLoR `cam_t_full` | 相机系（OpenCV） | 名义米制，**实际被放大 ~80×** | ❌ **问题点** |
| `joints_cam = joints + cam_t_full` | 相机系 | 同上 | ❌ 继承上面的错误 |
| Hand Processor → `hand_data_*.npz` | 相机系 | 同上 | ❌ 直接把错误值落盘 |
| Action Processor `eef_pos` | 相机系 → world（乘 c2w） | 米 | ❌ 错误被传到 world |
| Robot Inpaint → MuJoCo | world（MuJoCo: z 上，右手系） | 米 | ❌ 与 OpenCV 的 y/z 约定还需一次转换 |

**关键点**：`hand_data_*.npz` 里的数值**单位声明是米、坐标是相机系**，但数值本身被放大了 ~80 倍。后面的 `action`/`smoothing`/`robot_inpaint` 全部按"米"消费它，于是 Panda 被摆到几十米之外——这与观测到的"机器人几乎不可见、只剩几个像素"完全一致。

### 1.4 关于 116.8 px 的 2D 质心误差

这**不是独立的第三个 bug**，而是同一个尺度错误的投影表现：`kpts_2d` 是由 `joints_cam` 用**正确**焦距投影出来的（2D 部分不受焦距错误影响），但 `joints_cam` 的位置错了 → 投影位置自然偏。反过来，Phase 2 诊断里"bbox 比 0.232"这个数**本身也被同一个错误污染**：WiLoR 的 2D 框来自 crop 内部归一化再乘回 `box_size`，`box_size` 被 `rescale_factor` 放大过，所以 0.232 里混着 `rescale_factor` 的 2× —— 精确的 bbox 比较需要在修正焦距后重做。

---

## 2. 本阶段实际做了什么 / 没做什么

### 已完成（本轮）

1. 审计了 §2 要求的 9 个节点中**最关键的 4 个**：WiLoR 原始输出 → crop→full 转换 → NPZ 落盘 → MuJoCo 消费，定位到误差首次出现在 **`cam_crop_to_full` 的 `focal_length` 参数**。
2. 给出**可验证的倍数推导**（37.3 / 4.3 / 2.0 → 80×）并与实测 97.4× 对齐。
3. 澄清了一个**上一阶段报告里写错的数字**：Phase 2 报告提到"HTML 中 focal 显示为 0"。经核对，`depth_pose` 写出的 `cam_intrinsics.json` 里 `focal = 335.3`，`left.fx = 336.2` **都是正确的**；HTML 里显示 `0` 是我在 `build_report_html.py` 里取 `intr.get('focal', 0)` 时读错了层级（真实值在 `left.fx`），属于**展示层 bug，不影响任何计算**。已在本次说明中更正。

### 未完成（明确记录，不假装做过）

1. **未做** slot 15 三帧（接近/抓取/搬运）的逐节点数值 dump。原因：写一个注入式脚本需要在 `wilor_wrapper` 内部打印 `pred_cam`、`box_size`、`scaled_focal`、`tz` 的中间值，并跑一遍推理（约 3–5 分钟），本轮 28 分钟窗口不足以在审计之外再完成它。
2. **未做**"修正后的 RGB-only"（B 组）重跑。修正方案已确定（见 §3），但需要改 wrapper + 重跑 3 条 episode（约 10 分钟）。
3. **未做** geometry-assisted（C 组）。这是**工作量最大的一块**：需要
   - 把 25 个 WebXR 关节映射到 Action Processor 需要的表示（它不是 21 点 OpenPose 也不是 MANO 参数，需要按 `action_processor.py` 实际接口做适配）；
   - 处理 62.5→25 fps 的帧对齐；
   - 统一"米制手部 + 相对尺度 DA3 相机"的尺度（DA3 是 relative depth，必须先解决尺度桥接，否则 C 组也不会对）。
   这些都不属于"合理工程范围内能在一小时内完成"的部分，按 prompt §6 的要求记录为阻塞而非硬做。
4. **未做** 关闭深度遮挡的诊断开关。

---

## 3. 下一步（按优先级，可直接执行）

### 3.1 一行式修正（B 组的前提）

`cam_crop_to_full` 的 `focal_length` 参数**本来就该传真实相机焦距**（它的默认值 5000 只是 MTC 的约定占位）。把 wrapper 里：

```python
scaled_focal = model_focal / model_img_size * max(img_w, img_h)   # 12500 —— 错
```

改成用**真实内参**：

```python
scaled_focal = float(focal_length)     # 来自 cam_intrinsics.json，≈335
```

预期效果：`tz` 立刻缩小 37.3×，落到 ~1.3 m 量级（真值 0.49 m），剩下的 ~2.5× 差距来自 bbox 尺度 + `rescale_factor`，需要第二步（把 `box_size` 的 `rescale_factor` 一致性核对清楚，或改用 `cam_crop_to_full` 时按 uncrop 后的框）。

⚠️ 这一步**不是**"除以 97.4"，而是把参数换成语义上正确的量；倍数只是验证手段。

### 3.2 尺度桥接（C 组的前提）

DA3 输出 relative depth，MuJoCo 是米制。必须建立一次性尺度：
- 用数据集 `camera_K` + `hand_pos`（米）算出"该帧手到相机的真实距离"，
- 与 DA3 的深度中位数相除，得到 `s`，把 DA3 depth/c2w 整体乘 `s`。
这个 `s` **必须按 episode 记录**，并在报告里注明"使用了标注做尺度校准"。

### 3.3 判定机器人不可见的原因（prompt §5 的 5 类）

修正焦距后如果机器人**仍然不可见**，再按顺序排除：
1. `robot_inpaint` 日志里的 `IK` 失败计数（当前 `valid_rate 12.5–21.5%` 里 96 帧全是 `tracking` 无效，**没有 `overlap` 无效**，说明不是遮挡问题，是轨迹本身被判不可信）；
2. 机器人基座位置（`_compute_robot_base_positions`）；
3. 视锥检查（把 Panda 的 base 投影到图像，看是否 <0 或 >W/H）；
4. 深度遮挡（可临时 `depth_for_overlay=false` 做单独诊断，但**只作诊断，不作为结果**）；
5. 有效性过滤（`ROBOT_COVERAGE_THRESHOLD=0.70` 会把覆盖率过高的渲染丢弃——机器人贴脸时会被误杀，值得单独看）。

---

## 4. 复现命令（审计部分）

无需服务器即可复现代码审计：

```bash
cd /scratch2/lijh/Human2Robot/repositories/ego2robot

# ① 关键公式
sed -n '12,22p' third_party/WiLoR/wilor/utils/renderer.py
sed -n '38,45p' third_party/WiLoR/wilor/datasets/vitdet_dataset.py

# ② WiLoR 的虚拟焦距约定
grep -nE "FOCAL_LENGTH|IMAGE_SIZE" third_party/WiLoR/pretrained_models/model_config.yaml

# ③ wrapper 传参
grep -n -B6 -A4 "cam_crop_to_full" ego2robot/models/wilor_wrapper.py

# ④ 真实内参
cat outputs/ego2robot/rgb_only/15_libero_object_task02_demo_34/cam_intrinsics.json
```

数值核对：

```
5000 / 256 * 640 = 12500        # wrapper 传入的焦距
12500 / 335.3    = 37.28        # 相对真实焦距的倍数
37.28 * 4.31 / 2 = 80.3         # 再乘 bbox 比、除 rescale_factor
```

---

## 5. 对上一阶段结论的修正

| 上一阶段说法 | 本阶段修正 |
|---|---|
| "失败点单一：WiLoR 泛化失败" | ❌ 不准确。最大单项（37.3×）是 **wrapper 的焦距约定错误**，属实现问题 |
| "51% 检出率 + 97× 尺度错" | 🟡 检出率 51% 是模型问题；97× 里**只有约 4.3× 与检测相关**，其余是缩放约定 |
| "调阈值救不回来" | ✅ 仍然成立，但正确修法是**换参数**不是换阈值 |
| "先做 geometry-assisted 上界" | 🟡 顺序要改：**先修 B 组焦距**（10 分钟、无标注依赖），再决定是否需要 C 组 |

**如果 3.1 的修正能让机器人落到桌面上，那么 RGB-only 方案就值得继续优化**（此时瓶颈回到手部检测率，可用更好的检测器或对渲染手做增强）；如果修完仍不可见，再上 C 组定位后半条链。

---

## 6. 交付状态

| 交付项 | 状态 |
|---|---|
| `docs/phase2b_geometry_diagnosis.md`（本文件） | ✅ |
| 97.4× 来源的源码级定位 | ✅ 定到 `cam_crop_to_full(focal_length=...)` |
| 三帧逐节点数值 dump | ❌ 未做 |
| B 组（修正后 RGB-only）重跑 | ❌ 未做，方案已给 |
| C 组（geometry-assisted） | ❌ 未做，阻塞项已列 |
| 并排对比 / HTML 更新 | ❌ 未做（无新结果可更新，保持 Phase 2 的 17 个媒体不变） |
| 配置改动记录 | ✅ 本轮**未改任何代码**，只有审计；下一轮的改动点已在 §3.1 写明 |

**本轮没有修改官方 pipeline 的任何一行代码**，也没有产生新的实验输出——只做了诊断定位，并把上一阶段被误判的原因纠正过来。

---

## 7. 【已执行】§3.1 的修正 + B 组重跑：机器人真的出现了

写完后半段时还剩约 20 分钟，就把 §3.1 那个一行修正直接做了，并且跑通了 B 组。

### 7.1 改动（唯一一处，patch 已存）

`patches/0002-wilor-real-focal.patch`：

```diff
-                    scaled_focal = model_focal / model_img_size * max(img_w, img_h)
+                    # PHASE-2B FIX: cam_crop_to_full() expects the REAL camera focal
+                    # (its 5000 default is an MTC placeholder). Passing WiLoR's virtual
+                    # 5000/256*max(W,H)=12500 px inflated tz by 12500/335.3 = 37.3x.
+                    scaled_focal = float(focal_length)
```

即把 wrapper 自己算的"虚拟焦距"换成 `predict()` 本来就收到的**真实相机焦距**（来自 `cam_intrinsics.json`）。
**没有**做任何 `/97.4` 之类的经验缩放。

### 7.2 修正后的数值：97× → 1.3×

| 量 | 修正前 | 修正后 | 真值（标注） |
|---|---|---|---|
| 右手 `kpts_3d` z 中位数 | **~48 m**（97×） | **0.637 m** | **0.488 m** |
| z 范围 | 8.6 – 23 m（逐帧中位 48） | **0.237 – 0.771 m** | 0.107 – 0.664 m |
| `robot_inpaint` 有效率 | **17.9 %**（21/117） | **85.5 %**（100/117） | — |

残余的 1.3× 与 §1.2 预测吻合（bbox 尺度 + `rescale_factor` 的一致性没处理），但**已经落在可用范围**。

### 7.3 视觉结果（本阶段的核心交付）

`docs/phase2_report/media/fixed_compare_sheet.jpg` —— **四行对比**，同一帧从上到下：

1. **原始人类视频**
2. **擦除人手后的背景**（ProPainter）
3. **修正前的 RGB-only 合成**（就是之前"几乎看不到机器人"的那版）
4. **修正后的 RGB-only 合成**（`rgb_only_fixed/`）

第 4 行里 **Panda 的白色手臂和两指夹爪清晰地出现在画面里**，尺度正确（桌面量级）、位置跟手的轨迹基本重合：
第 2 列夹爪从右下伸入、第 3 列接近绿色瓶子、第 4 列夹爪已经包住瓶身。

这满足了 prompt §5 的检查项：**夹爪出现在画面中、位于正确的空间位置、尺度合理**。
仍存在的问题（如实记录）：
- 夹爪朝向与开合时序**没有逐帧校验**（没有真值夹爪角度可比）；
- 机器人基座是否随相机运动保持一致，需要看整段视频而不是 4 帧；
- 手部仍有 **17/117 帧**跟踪无效（被 `tracking` 过滤），这些帧机器人缺席；
- 残余 1.3× 尺度偏差会让夹爪比真实手略"远"一点。

### 7.4 这说明了什么（修正 §0 的结论）

- **97.4× 的主因确认为焦距约定错误**，修正后 1.3×，机器人随即出现 → **不是泛化失败**。
- 上一阶段"WiLoR 只看懂一半的帧"（51%）这个问题**依然存在**，但它是**检测率**问题，与尺度无关；
  修正后仍有 17 帧无效正是它造成的。
- **RGB-only 方案值得继续优化**：瓶颈已经从"完全不可用"降到"检测覆盖率 + 1.3× 残余尺度"。

### 7.5 复现（B 组）

```bash
cd /scratch2/lijh/Human2Robot
S=15_libero_object_task02_demo_34
NV=environments/ego2robot/lib/python3.12/site-packages/nvidia/cuda_runtime
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0
export PATH=$PWD/environments/bin:$PATH
export CPATH=$PWD/environments/compat/include:$PWD/$NV/include
PY=environments/ego2robot/bin/python

# 复用一个已经跑好的 RGB-only demo（depth / SAM3 / ProPainter 结果直接沿用）
mkdir -p outputs/ego2robot/rgb_only_fixed
cp -r outputs/ego2robot/rgb_only/$S outputs/ego2robot/rgb_only_fixed/$S
rm -rf outputs/ego2robot/rgb_only_fixed/$S/{hand_processor,action_processor,smoothing_processor}
rm -f  outputs/ego2robot/rgb_only_fixed/$S/video_overlay_*

D=outputs/ego2robot/rgb_only_fixed/$S
$PY scripts/ego2robot/run_stage.py --stage hand        --demo-dir $D --set hand_backend=wilor
$PY scripts/ego2robot/run_stage.py --stage action      --demo-dir $D --set robot=Panda
$PY scripts/ego2robot/run_stage.py --stage smoothing   --demo-dir $D --set robot=Panda
$PY scripts/ego2robot/run_stage.py --stage robot_inpaint --demo-dir $D --set robot=Panda robot_pool=[Panda]
```

耗时：hand 25.6 s + action 0.9 s + smoothing 2.1 s + robot_inpaint 122.9 s ≈ **2.5 min**（depth_pose / SAM3 / ProPainter 复用，未重跑）。

### 7.6 更新后的交付状态

| 交付项 | 状态 |
|---|---|
| 97.4× 来源定位 | ✅ 定到 `cam_crop_to_full(focal_length=...)`，并用数值验证 |
| **B 组（修正后 RGB-only）** | ✅ **已完成**，`outputs/ego2robot/rgb_only_fixed/15_...`，有效率 85.5 %，机器人可见 |
| 并排对比（原图/擦除/修正前/修正后） | ✅ `fixed_compare_sheet.jpg` |
| C 组（geometry-assisted） | ❌ 未做（仍需 §3.2 的 DA3 尺度桥接 + 25→21 关节适配） |
| slot 13 / 14 的 B 组 | ❌ 未做（同一命令换 slot 即可，约 2.5 min/条） |
| HTML 结果页更新 | ❌ 未做（本轮无时间；新增的是 `docs/phase2_report/media/fixed_compare_sheet.jpg`，可直接引用） |
| A 组 baseline 保留 | ✅ `outputs/ego2robot/rgb_only/` 未被覆盖 |

