# Phase 4 失败实验冻结（v1，2026-12-11 12:50 +0800）

这份文件冻结"NaN 全黑"那一轮实验的全部条件，供后续对照。**修订版 v2（权重修复后重跑）另立文件**，
本文件不再改动。

## 1. 代码与环境

| 项 | 值 |
|---|---|
| 仓库路径 | `/scratch2/lijh/Human2Robot/repositories/robotryon`（git 工作树，上游 `ba0b2dd1c6c1236d2a586c39e805abe870bd4964` + 本相位补丁） |
| 主仓库提交 | `c6ab71f`（Windows 侧 `D:\python\Human2Robot`） |
| Python | 3.12.16，`environments/robotryon` |
| torch | 2.6.0+cu124（CUDA 12.4） |
| diffusers | 0.43.0（PyPI） |
| transformers | 5.15.0 |
| peft | 0.20.0 |
| accelerate | **1.6.0** |
| huggingface-hub | 1.33.0 |
| tokenizers | 0.22.2 |
| numpy | 1.26.4 |
| GPU | 5× NVIDIA A40 45403 MiB，驱动见 `nvidia-smi` |
| 系统 | CentOS 7，glibc 2.17（→ torch 2.8 的 manylinux_2_28 wheel 装不上） |

快照原文：`logs/phase4_freeze/env_snapshot.txt`。

## 2. 官方 Demo 的真实依赖（本次才拿到）

来源：`https://huggingface.co/spaces/RyanL22/RoboTryOn/raw/main/requirements.txt`（已存 `official_space/requirements.txt`）

```
torch==2.8.0
torchvision==0.23.0
diffusers @ git+https://github.com/huggingface/diffusers@90b4e34e79a86ec5e7f2437634fe95ecd2108796
transformers==5.15.0
peft==0.20.0
accelerate==1.14.0
safetensors / huggingface_hub / numpy<2 / scipy / opencv-python-headless / pillow
```

Demo 还钉死了基础模型 revision（`core.py` 顶部）：

```python
FLUX_REVISION = "32773329fbe7e81a90ef971740e8ba4b0364ecf3"
LTX_REVISION  = "a6de4b5354f078db24d9cf4778c14846788aea3d"   # 注释：later LTX revisions add components
```

与冻结环境的三处差异：**torch 2.6 vs 2.8**（glibc 限制，无法装）、**diffusers 0.43.0 vs git 90b4e34**、
**accelerate 1.6.0 vs 1.14.0**。numpy 1.26.4 已满足 `<2`。

## 3. 权重与完整性校验（本轮最重要的证据）

官方 LFS OID 取自 `HEAD /resolve/<rev>/<path>` 的 `x-linked-etag`；本地用 `sha256sum`。
逐文件对照见 `logs/phase4_freeze/sha256.txt` 与报告 §7.5。

| 文件 | 结果 |
|---|---|
| `LTX/transformer_full/*`（4 片，35.37 GB） | ✅ 4/4 与官方 OID 一致 |
| `LTX/text_encoder/*`（5 片，22.28 GB） | ✅ 5/5 一致 |
| `LTX/ltx-2.5-22b-distilled-lora-450-bf16.safetensors` | ✅ 一致 |
| `LTX/vae`、`vocoder`、`audio_vae` | ✅ 一致 |
| **`LTX/connectors/diffusion_pytorch_model.safetensors`（6.34 GB）** | ❌ **sha256 不一致（大小相同）** |
| **`LTX/diffusion_decoder/diffusion_pytorch_model.safetensors`（0.83 GB）** | ❌ **sha256 不一致** |
| `FLUX/transformer/*`、`FLUX/vae`、`FLUX/text_encoder/model-00001` | ✅ 一致 |

坏文件产生原因：12-10 20:14–21:19 之间，我为提速先后启动过 12 路、6 路、8 路区间下载，
多批 worker **同时向同名 `.part_*` 追加**，随后按分片顺序拼接。分片长度正确、总大小正确，
**内容因此错位**。当时的校验只有"总字节数"，无法发现。

## 4. 失败实验的配置与日志索引

| 运行 | 配置 | 日志 | 结果 |
|---|---|---|---|
| 主跑（出黑视频） | `frames_range=[49,145]`、1024×576、`same_res`、`sequential` offload | `logs/robotryon/stage3_seq_slot15.log` | 89 帧全黑；latent (1,128,8,18,32) NaN=100% |
| 短片段诊断 | `frames_range=[49,49]`、1024×576 | `logs/robotryon/stage3_diag3.log` | 两段（57f / 33f）NaN |
| 降分辨率 | `frames_range=[49,49]`、512×288 | `logs/robotryon/stage3_up.log`（upsample 模式）、`stage3_lowres.log` | NaN |
| 关蒸馏 LoRA | 同上，`ROBOTRYON_NO_DISTILLED=1` | `logs/robotryon/stage3_nodist.log` | NaN |
| SDPA backend | `model.attention_backend=null` | `logs/robotryon/stage3_sdpa.log` | NaN |
| model offload | 跳过 prompt_enhancer、512×288 | `logs/robotryon/stage3_moff.log` | OOM |
| 三卡手工切分 | 3×A40、48 blocks | `logs/robotryon/stage3_shard*.log` | RoPE 张量跨卡报错 |

原始失败证据：`outputs/robotryon/rgb_only/slot15/video/video_ego_view.mp4`（89 帧、1024×576、均值 0、max 0）。

## 5. 冻结结论（v1）

- 单卡 A40 装不下"官方 demo 的文件集 + 双 adapter"（≈50 GiB 常驻 vs 44.34 GiB 可用），
  `pipe.to("cuda")` 必然 OOM —— 这一条已证实。
- **NaN 的根因当时未定位**；v1 报告把 NaN 归因于"硬件容量"不成立。
- v1 的实验条件里存在**两个损坏的权重文件**（`connectors`、`diffusion_decoder`），
  它们是 NaN 的**首要嫌疑**，必须在修复后重跑同一配置才能下结论。
- 其它与官方的差异（torch/diffusers/accelerate 版本、prompt_enhancer 组件、offload 方式）
  在坏权重修复后逐个单变量验证。
