# Phase 4 — RoboTryOn 复现材料索引

对应的中文报告是 [`../phase4_robotryon_report.md`](../phase4_robotryon_report.md)，
可离线浏览的网页是 [`index.html`](index.html)（视频已转成 H.264 + yuv420p + faststart，浏览器可直接播放）。

## 目录内容

| 路径 | 内容 |
|---|---|
| `media/stage1_slot{15,13,14}.jpg` | stage ① 产物可视化：红色=人类手臂/手掩码，绿色=物体掩码，黄线=重定向后的 17 关键点 |
| `media/keyframe_sheet_slot{15,13,14}.jpg` | stage ② 结果：左=人类关键帧，右=官方 FLUX 模型生成的机器人关键帧 |
| `media/quality_slot{15,13,14}.jpg` | stage ③ 结果：同一相对时刻的人类 / 机器人对照（4 行） |
| `media/timeline_slot{15,13,14}.jpg` | 生成视频的时间轴（等间隔 6 帧），用于判断运动连续性 |
| `media/compare_slot{15,13,14}.mp4` | 人机并排播放视频（H.264） |
| `media/robot_slot{15,13,14}.mp4` | stage ③ 生成视频（H.264，直接可播） |
| `FREEZE_v2.md` | 最终冻结：代码 / 环境 / 配置 / 权重版本与校验 |
| `media/reference_shadow_ego.png` | 目标机器人参考图（Shadow Hand，由 MJCF 渲染，白底） |
| `logs/` | 关键运行日志（probe、三卡切分、官方环境复跑、权重重下、环境构建）与 `sha256.txt` 全集 |
| `official_space/` | 官方 Demo 的 core.py / requirements.txt / 视频配置 / 钉死的 revision |
| `FREEZE_v1.md` | 失败实验冻结记录 |
| `index.html` | 汇总网页（方法、三条样例、与 Ego2Robot/Mitty 的并排对照、复现状态） |
| `html/media/` | 网页用到的全部图片与 20 fps 视频片段（相对路径，可直接拷贝） |

## 跑在服务器上的原始产物

`/scratch2/lijh/Human2Robot/outputs/robotryon/`（不入库，体积原因）：

```
rgb_only/slot15/episode/      meta.json hands.npz keypoints_ego_view.npz hand_state_ego_view.npz
                              keyframes.json mask_ego_view.mp4 object_mask_ego_view.mp4 video_ego_view.mp4
rgb_only/slot15/keyframes/episode/   keyframe_ego_view_0000{00,54,93}.png
                                     mask_ego_view_0000{00,54,93}.png cond_ego_view_000093.png keyframes.json
rgb_only/slot15/keyframe_eval.json   mask 外/内 PSNR、重绘比例
reference/shadow_ego.png
```

## 复现入口

```bash
bash scripts/robotryon/run_stage1.sh <video> <episode> "<caption>" ego_view <object prompt>
bash scripts/robotryon/run_stage2.sh <episode dir> <episode>
bash scripts/robotryon/run_stage3.sh <episode dir> <keyframes dir> <episode>   # 需 LTX 权重
python scripts/robotryon/render_reference.py --embodiment configs/robotryon/shadow_ego.yaml --out <png>
python scripts/robotryon/eval_keyframes.py --episode <ep dir> --keyframes <stage-2 dir>
```
