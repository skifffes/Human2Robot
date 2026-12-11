# Phase 4 冻结（v2，2026-12-11 16:45 +0800）

这是**最终交付状态**的冻结记录。v1 的失败实验条件见 `FREEZE_v1.md`（已作废，仅作证据保留）。

## 1. 代码

| 项 | 值 |
|---|---|
| 主仓库 | `D:\python\Human2Robot`，提交见 `git log` 最后一条 Phase 4 v2 提交 |
| 上游仓库 | `ryan-seungyong-lee/RoboTryOn @ ba0b2dd1c6c1236d2a586c39e805abe870bd4964` |
| 本地改动 | `patches/0102`（SAM3 本地权重）、`0103`（LTX offload/dtype 开关）、`0104`（跳过 prompt_enhancer，累计 diff） |
| 新增脚本 | `scripts/robotryon/{run_stage1.sh,run_stage2.sh,run_stage3.sh,run_stage3_shard.py,run_stage3_offload.py,diag_stage3_nan.py,viz_*.py,eval_keyframes.py,render_reference.py,fetch_ranged.py,fetch_base_models.sh,run_stage1.sh,build_report_html.py}` |
| Stage ④ | **不在本轮范围**（代码保留，未运行） |

## 2. 环境（冻结）

| 环境 | 用途 | 关键版本 |
|---|---|---|
| `environments/robotryon` | 主流程（①②③ 实际使用） | torch 2.6.0+cu124、diffusers 0.43.0、transformers 5.15.0、peft 0.20.0、accelerate 1.6.0、hub 1.33.0、numpy 1.26.4 |
| `environments/robotryon_ltx` | 对齐官方 revision 的对照环境 | diffusers **0.40.0.dev0（git 90b4e34）**、accelerate **1.14.0**，其余同上；输出与主环境**逐像素一致** |
| `environments/hawor` | HaWoR（stage ① 子进程） | torch 2.6.0+cu124 + yacs/timm/chumpy/lap |
| 系统 | CentOS 7 / glibc 2.17；**torch 2.8 装不上**（wheel 为 manylinux_2_28） | — |
| GPU | 5× NVIDIA A40 45403 MiB | — |

未改动：`environments/ego2robot`、`environments/mitty`（误装的 accelerate 1.14 已还原为 1.6.0）。

## 3. 权重（全部按官方 LFS sha256 校验）

| 权重 | 版本 | 校验 |
|---|---|---|
| `RyanL22/RoboTryOn` | 7 文件 3.98 GB | ✅ 逐字节 + safetensors 头 |
| `FLUX.2-klein-base-9B` | revision `32773329…`（demo 钉的） | ✅ transformer/vae/text_encoder 与官方 OID 一致 |
| `LTX-2.5-Diffusers` | main（与 demo 钉的 `a6de4b53…` 的组件一致） | ✅ transformer_full/4、text_encoder/5、vae、vocoder、audio_vae、蒸馏 LoRA 一致；**`connectors` 曾损坏，已重下并校验 `3100defa…`** |
| Depth-Anything-V2-Large-hf | 官方 id | ✅ 已缓存（Stage ④ 备用，本轮未用） |

完整表：`logs/sha256.txt`。

## 4. 配置

`configs/video/infer.yaml`（与官方 Space 逐字节相同）：
`1024×576`、`fps 20`、`frames_range [49,145]`、`two_stage.mode same_res`（8+3 步）、
`steps 30`（stage ②）/`guidance 3.5`/`seed 2024`、`mask_human true`、`stereo false`。
**未做任何超参调整。**

## 5. 产物

```
outputs/robotryon/rgb_only/slot15/episode/           stage ① 产物
outputs/robotryon/rgb_only/slot15/keyframes/episode/ stage ② 关键帧
outputs/robotryon/rgb_only/slot15/video/             stage ③ 视频（89 帧）
outputs/robotryon/rgb_only/slot13/video/             stage ③ 视频（97 帧）
outputs/robotryon/rgb_only/slot14/video/             stage ③ 视频（105 帧，失败案例）
outputs/robotryon/rgb_only/slot15/video_black_v1/    v1 全黑证据（保留）
```

## 6. 结论

- **Phase 4 在"视频生成"范围内复现完成**：官方 ①→②→③ 三段代码、官方权重、官方配置，
  3 条 LIBERO-Ego 片段产出可播放的机器人视频。
- NaN 根因：**`connectors` 权重下载损坏**（sha256 不符），已修复并加入校验。
- Stage ④ 不属于本轮研究范围（IDM 的 embodiment 限制记录在报告 §8.3）。
