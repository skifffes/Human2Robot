#!/usr/bin/env python3
"""Build the Phase-3 (Mitty) HTML report with relative paths only."""
from __future__ import annotations

import glob
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "mitty")
REPORT = os.path.join(OUT, "report")
MEDIA = os.path.join(REPORT, "media")

STAGES = [
    ("官方代码 showlab/Mitty", "ok"),
    ("官方权重 epic_5B.ckpt (1.59 GB)", "ok"),
    ("基础模型 Wan2.2-TI2V-5B-Diffusers (31.85 GB)", "ok"),
    ("独立环境 environments/mitty (torch 2.6 + diffusers 0.33)", "ok"),
    ("RGB-only 输入（224x416 / 81 帧 / 24 fps）", "ok"),
]


def collect():
    os.makedirs(MEDIA, exist_ok=True)
    items = []
    for p in sorted(glob.glob(os.path.join(OUT, "rgb_only", "**", "compare_*.mp4"), recursive=True)):
        dst = os.path.join(MEDIA, os.path.basename(p))
        shutil.copy2(p, dst)
        items.append((os.path.basename(p), "compare"))
    for p in sorted(glob.glob(os.path.join(OUT, "rgb_only", "**", "compare_sheet_*.jpg"), recursive=True)):
        shutil.copy2(p, os.path.join(MEDIA, os.path.basename(p)))
    for p in sorted(glob.glob(os.path.join(OUT, "rgb_only", "**", "batch_0.mp4"), recursive=True)):
        name = "official_" + os.path.basename(os.path.dirname(p)) + ".mp4"
        shutil.copy2(p, os.path.join(MEDIA, name))
        items.append((name, "official"))
    return items


def metrics_rows():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "rgb_only", "**", "infer_meta_*.json"), recursive=True)):
        d = json.load(open(p))
        rows.append(
            f"<tr><td>{d.get('name','')}</td><td>{d.get('frames','')}</td>"
            f"<td>{d.get('seconds','')}</td><td>{d.get('peak_vram_gb','')}</td>"
            f"<td>{d.get('gpu','')}</td><td>{d.get('seed','')}</td></tr>")
    return "\n".join(rows) or "<tr><td colspan=6>（无记录）</td></tr>"


def main():
    items = collect()
    videos = "".join(
        f'<figure><video src="media/{n}" controls loop playsinline width="100%"></video>'
        f'<figcaption>{n}</figcaption></figure>'
        for n, kind in items if kind == "compare")
    officials = "".join(
        f'<figure><video src="media/{n}" controls loop playsinline width="100%"></video>'
        f'<figcaption>{n}（官方输出：左=输入人手 / 中=生成机器人 / 右=GT 占位）</figcaption></figure>'
        for n, kind in items if kind == "official")
    sheets = "".join(
        f'<figure><img src="media/{os.path.basename(p)}" width="100%">'
        f'<figcaption>{os.path.basename(p)}（行=原视频 / Ego2Robot B / Mitty）</figcaption></figure>'
        for p in sorted(glob.glob(os.path.join(MEDIA, "compare_sheet_*.jpg"))))
    flags = "".join(f'<span class="flag ok2">{t}</span>' for t, _ in STAGES)

    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Phase 3 — Mitty 复现（LIBERO-Ego）</title>
<style>
body{{font-family:-apple-system,"Segoe UI",system-ui,sans-serif;background:#0f1216;color:#d8dee6;margin:0;padding:28px;line-height:1.6}}
h1{{font-size:24px;margin:0 0 6px}} h2{{font-size:17px;margin:30px 0 12px;color:#9fd0ff;border-bottom:1px solid #223;padding-bottom:6px}}
.sub{{color:#8b98a8;font-size:13px}}
.flag{{display:inline-block;font-size:12px;padding:3px 9px;border-radius:11px;margin:3px 6px 3px 0;background:#1b2430;border:1px solid #2b3a4c}}
.flag.ok2{{border-color:#2f6b45;color:#9ee6a5}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:16px}}
figure{{margin:0;background:#151b23;border:1px solid #223040;border-radius:8px;padding:8px}}
figcaption{{font-size:12px;color:#8b98a8;margin-top:6px;word-break:break-all}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 4px}}
th,td{{border:1px solid #223040;padding:6px 9px;text-align:left}} th{{background:#161e28;color:#9fd0ff}}
code{{background:#1b2430;padding:1px 5px;border-radius:4px;font-size:12px}}
.note{{background:#161e28;border-left:3px solid #4a7fb5;padding:10px 14px;margin:12px 0;font-size:13px}}
</style></head><body>
<h1>Phase 3 — Mitty：扩散式 Human→Robot 视频生成（LIBERO-Ego）</h1>
<div class="sub">官方代码 + 官方权重，RGB-only；与 Ego2Robot 直接对照。生成于 2026-12-08。</div>
<div style="margin-top:10px">{flags}</div>

<h2>1. 三条测试视频的对照</h2>
<div class="note">每行从上到下：<b>原始人类视频</b> / <b>Ego2Robot B（RGB-only，焦距+判手修正）</b> / <b>Mitty 生成</b>。
两段时长不同（Mitty 81 帧@24fps=3.375 s，源 4.68 s），已按<b>归一化时间</b>对齐到 96 帧。</div>
<div class="grid">{videos}</div>

<h2>2. 关键帧拼图（接触区域可放大查看）</h2>
<div class="grid">{sheets}</div>

<h2>3. 官方脚本原始输出</h2>
<div class="note">这是 <code>src/wan2_inference_plus.py</code> 直接写出的 mp4，未做任何后处理，用于证明没有二次编辑。</div>
<div class="grid">{officials}</div>

<h2>4. 推理耗时与显存</h2>
<table><tr><th>episode</th><th>帧数</th><th>秒</th><th>峰值显存 (GB)</th><th>GPU</th><th>seed</th></tr>
{metrics_rows()}
</table>

<h2>5. 与 Ego2Robot 的差别（一句话）</h2>
<div class="note">
Ego2Robot 走「显式三维重建 → 重定向 → MuJoCo 渲染 → 合成」的几何路线，机器人是<b>渲染出来的</b>，因此可以保证基座/IK 的物理合理性；
Mitty 是<b>扩散生成</b>，直接学习「人手 → 机器人手臂」的像素级映射，不显式建模三维，因此时序与结构稳定性依赖模型先验。
两者在本项目中都只用 RGB 输入。
</div>
</body></html>"""
    os.makedirs(REPORT, exist_ok=True)
    with open(os.path.join(REPORT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    n = len(glob.glob(os.path.join(MEDIA, "*")))
    print(f"[html] {os.path.join(REPORT,'index.html')}")
    print(f"[html] {n} media files")


if __name__ == "__main__":
    main()
