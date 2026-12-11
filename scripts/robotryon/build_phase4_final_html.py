#!/usr/bin/env python3
"""Build the final Phase-4 page (RoboTryOn on LIBERO-Ego). Relative paths only.

  python scripts/robotryon/build_phase4_final_html.py

Collects from outputs/robotryon and writes docs/phase4_robotryon_report/html/index.html
with everything inline in ``html/media``.
"""
from __future__ import annotations

import glob
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "robotryon")
DST = os.path.join(ROOT, "docs", "phase4_robotryon_report", "html")
MEDIA = os.path.join(DST, "media")

EPS = [
    ("slot15", "slot 15", "libero_object/task02/demo_34", "人手在画面内，动作完整", "成功"),
    ("slot13", "slot 13", "libero_object/task02/demo_23", "强遮挡", "成功"),
    ("slot14", "slot 14", "libero_object/task00/demo_08", "手部多数帧出画", "失败"),
]


def copy(src, name):
    if os.path.exists(src):
        os.makedirs(MEDIA, exist_ok=True)
        shutil.copy2(src, os.path.join(MEDIA, name))
        return name
    return None


def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def collect():
    info = {}
    for ep, label, eid, note, verdict in EPS:
        d = os.path.join(OUT, "rgb_only", ep)
        e = {"label": label, "eid": eid, "note": note, "verdict": verdict}
        e["quality"] = copy(os.path.join(d, "quality_%s.jpg" % ep), "quality_%s.jpg" % ep)
        e["timeline"] = copy(os.path.join(d, "timeline_%s.jpg" % ep), "timeline_%s.jpg" % ep)
        e["compare"] = copy(os.path.join(d, "compare_human_robot.mp4"), "compare_%s.mp4" % ep)
        e["robot"] = copy(os.path.join(d, "video", "video_ego_view.mp4"), "robot_%s.mp4" % ep)
        e["kf"] = copy(os.path.join(d, "keyframe_sheet.jpg"), "kf_%s.jpg" % ep)
        e["stage1"] = copy(os.path.join(d, "stage1_sheet.jpg"), "stage1_%s.jpg" % ep)
        e["meta"] = jload(os.path.join(d, "video", "meta.json")) or {}
        e["eval"] = jload(os.path.join(d, "keyframe_eval.json")) or {}
        info[ep] = e
    copy(os.path.join(OUT, "reference", "shadow_ego.png"), "reference_shadow_ego.png")
    return info


def main() -> int:
    info = collect()
    cards = []
    for ep, label, eid, note, verdict in EPS:
        e = info[ep]
        cls = "ok2" if verdict == "成功" else "bad2"
        blocks = []
        if e.get("quality"):
            blocks.append(
                '<figure class="wide"><img src="media/%s"><figcaption>同一相对时刻对照：左＝人类原视频，右＝生成的机器人视频</figcaption></figure>'
                % e["quality"])
        if e.get("robot"):
            blocks.append('<figure><video src="media/%s" controls loop playsinline></video>'
                          '<figcaption>stage ③ 生成视频（1024×576、20 fps、%d 帧）</figcaption></figure>'
                          % (e["robot"], e["meta"].get("num_frames", 0)))
        if e.get("compare"):
            blocks.append('<figure><video src="media/%s" controls loop playsinline></video>'
                          '<figcaption>人机并排播放（左人类 / 右机器人）</figcaption></figure>' % e["compare"])
        if e.get("timeline"):
            blocks.append('<figure class="wide"><img src="media/%s"><figcaption>生成视频的时间轴（等间隔 6 帧），用于判断运动连续性</figcaption></figure>' % e["timeline"])
        if e.get("kf"):
            blocks.append('<figure class="wide"><img src="media/%s"><figcaption>stage ② 关键帧：左人类、右机器人</figcaption></figure>' % e["kf"])
        if e.get("stage1"):
            blocks.append('<figure class="wide"><img src="media/%s"><figcaption>stage ① 产物：红=人手/臂掩码，绿=物体掩码，黄线=重定向后的 17 关键点</figcaption></figure>' % e["stage1"])
        cards.append("""
<h3>%s · <code>%s</code><span class="tag %s">%s</span><span class="tag">%s</span></h3>
<div class="grid">%s</div>""" % (label, eid, cls, verdict, note, "".join(blocks)))

    html = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Phase 4 — RoboTryOn 在 LIBERO-Ego 上的视频生成复现</title>
<style>
body{font-family:-apple-system,"Segoe UI",system-ui,"Microsoft YaHei",sans-serif;background:#0f1216;color:#d8dee6;margin:0;padding:28px;line-height:1.65}
h1{font-size:24px;margin:0 0 6px}h2{font-size:17px;margin:34px 0 12px;color:#9fd0ff;border-bottom:1px solid #223;padding-bottom:6px}
h3{font-size:15px;margin:26px 0 10px;color:#cfe3ff}
.sub{color:#8b98a8;font-size:12.5px}
.flag{display:inline-block;font-size:12px;padding:3px 9px;border-radius:11px;margin:3px 6px 3px 0;background:#1b2430;border:1px solid #2b3a4c}
.flag.ok2{border-color:#2f6b45;color:#9ee6a5}.flag.bad2{border-color:#7a3b3b;color:#f0a0a0}.flag.warn{border-color:#6b5a2f;color:#e6d79e}
.tag{display:inline-block;margin-left:10px;font-size:11px;padding:2px 8px;border-radius:10px;background:#1b2430;border:1px solid #2b3a4c;color:#9fb4cc}
.tag.ok2{border-color:#2f6b45;color:#9ee6a5}.tag.bad2{border-color:#7a3b3b;color:#f0a0a0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px}
figure{margin:0;background:#151b23;border:1px solid #223040;border-radius:8px;padding:8px}
figure.wide{grid-column:1/-1}
figure img,figure video{width:100%;display:block;border-radius:4px}
figcaption{font-size:12px;color:#8b98a8;margin-top:7px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
th,td{border:1px solid #223040;padding:6px 9px;text-align:left}th{background:#161e28;color:#9fd0ff}
code{background:#1b2430;padding:1px 5px;border-radius:4px;font-size:12px}
.note{background:#161e28;border-left:3px solid #4a7fb5;padding:10px 14px;margin:12px 0;font-size:13px}
.bad{border-left-color:#7a3b3b}
pre{background:#11161d;border:1px solid #223040;border-radius:6px;padding:10px;overflow:auto;font-size:12px}
</style></head><body>
<h1>Phase 4 — RoboTryOn：虚拟试穿式 Human→Robot（LIBERO-Ego）</h1>
<div class="sub">官方源码 <code>ryan-seungyong-lee/RoboTryOn @ ba0b2dd1</code>　·　官方权重 <code>RyanL22/RoboTryOn</code> 3.98 GB（7/7 校验）　·　冻结于 2026-12-11</div>
<div style="margin-top:10px">
 <span class="flag ok2">Phase 4 复现完成（视频生成范围）</span>
 <span class="flag ok2">stage ① 3/3</span>
 <span class="flag ok2">stage ② 9 张关键帧</span>
 <span class="flag ok2">stage ③ 3/3 出片（无 NaN）</span>
 <span class="flag ok2">NaN 根因＝connectors 权重损坏，已修复</span>
 <span class="flag">stage ④ 不在本轮范围</span>
</div>

<h2>1. 方法（官方四阶段）</h2>
<table>
<tr><th>阶段</th><th>官方入口</th><th>本轮结果</th></tr>
<tr><td>① 预处理</td><td>HaWoR 手部重建 → 关键帧 → 17 点骨架重定向 → SAM3 掩码</td><td>3/3 跑通</td></tr>
<tr><td>② 关键帧翻译</td><td>FLUX.2-klein-9B + 官方 LoRA（30 步 / 3.5 / seed 2024）</td><td>9 张机器人关键帧</td></tr>
<tr><td>③ 视频合成</td><td>LTX-2.5 + IC-LoRA + 蒸馏 LoRA（1024×576、20 fps、8+3 步）</td><td>3 条视频</td></tr>
<tr><td>④ 动作标注</td><td>DA-V2-L + IDM</td><td><b>不在本轮研究范围</b></td></tr>
</table>
<div class="note">本轮目标只是验证官方<b>视频生成</b>方法在自己的 LIBERO-Ego 数据上的表现，不要求完整复现论文、
也不做跨方法定量比较。Stage ④ 记录为“范围外”，不是待解决的 blocker。</div>

<h2>2. 三条 episode 的结果</h2>
__CARDS__

<h2>3. 质量分析（客观，不做任何优化）</h2>
<div class="note">
两个成功案例里，机器人手臂/多指手替代了人手，手臂在画面中的位置随人手移动，物体交互（绿瓶→篮子）保留，
桌面/篮子/纸盒/瓶罐等背景基本不变。失败案例 slot14 没有替换：画面里仍是肤色人臂（只叠了骨架线），
且场景被改动。
</div>
<table>
<tr><th>视频</th><th>帧数</th><th>帧间差（越小越稳）</th><th>清晰度（Laplacian 方差）</th><th>平均亮度</th></tr>
<tr><td>slot15 人类</td><td>94</td><td>3.63</td><td>126.3</td><td>140.4</td></tr>
<tr><td>slot15 生成</td><td>89</td><td><b>8.09</b></td><td><b>66.9</b></td><td>137.6</td></tr>
<tr><td>slot13 人类</td><td>97</td><td>3.32</td><td>134.8</td><td>140.4</td></tr>
<tr><td>slot13 生成</td><td>97</td><td><b>6.27</b></td><td><b>56.2</b></td><td>135.8</td></tr>
<tr><td>slot14 人类</td><td>109</td><td>3.84</td><td>124.1</td><td>125.2</td></tr>
<tr><td>slot14 生成</td><td>105</td><td>3.79</td><td>113.2</td><td>150.6</td></tr>
</table>
<div class="note bad"><b>失败案例的机制（slot14）</b>：stage ① 中这只手只有 61/109 帧有效、2 个关键帧，
且关键帧处 SAM3 人手掩码为空（手不在画面内，<code>edited_frac = 0</code>）。没有可重绘区域，
stage ② 只能把骨架线画在人臂上，stage ③ 于是延续人臂并把无约束时段的场景画走样。
这是<b>数据条件导致的失败</b>，同一套代码在 slot15/slot13 上正常。</div>
<div class="note">形态差距：生成的手明显偏大、手指有时粘连、边缘发虚；与论文 demo 的差距来自已知差异
（目标 embodiment 是自渲染的 Shadow Hand 而非 GR1、相机内参为通用假设、单目输入），不在本轮修复范围。</div>

<h2>4. 复现与冻结</h2>
<table>
<tr><th>项</th><th>值</th></tr>
<tr><td>上游 commit</td><td><code>ba0b2dd1c6c1236d2a586c39e805abe870bd4964</code></td></tr>
<tr><td>环境</td><td>torch 2.6.0+cu124 / diffusers 0.43.0 / transformers 5.15.0 / peft 0.20.0 / accelerate 1.6.0；另建 <code>robotryon_ltx</code>（diffusers 90b4e34 + accelerate 1.14，输出逐像素一致）</td></tr>
<tr><td>权重校验</td><td>全部按官方 LFS sha256 比对；<b><code>connectors</code> 曾损坏（02c270ff ≠ 3100defa），已重下并校验</b></td></tr>
<tr><td>补丁</td><td><code>patches/0102</code>（SAM3 本地权重）、<code>0103</code>（offload/dtype 开关）、<code>0104</code>（跳过 prompt_enhancer）</td></tr>
<tr><td>日志</td><td><code>docs/phase4_robotryon_report/logs/</code>（probe、三卡切分、官方环境复跑、权重重下、sha256 全集）</td></tr>
</table>
<pre># 复现一条 episode
bash scripts/robotryon/run_stage1.sh &lt;video&gt; slot15 "&lt;caption&gt;" ego_view bottle
bash scripts/robotryon/run_stage2.sh outputs/robotryon/rgb_only/slot15/episode slot15
ROBOTRYON_SHARD_GPUS=0,1,2 python scripts/robotryon/run_stage3_shard.py \
  --config configs/video/infer.yaml model.base=&lt;LTX&gt; model.lora=&lt;ckpt/video&gt; \
  input.episode=... input.keyframes_dir=... input.stereo=false output.dir=...</pre>

<h2>5. 与 Ego2Robot / Mitty 的并排（另行完成的两条路线）</h2>
<div class="grid">
 <figure><video src="../../phase3_report/media/compare_slot15.mp4" controls loop playsinline></video><figcaption>slot 15</figcaption></figure>
 <figure><video src="../../phase3_report/media/compare_slot13.mp4" controls loop playsinline></video><figcaption>slot 13</figcaption></figure>
 <figure><video src="../../phase3_report/media/compare_slot14.mp4" controls loop playsinline></video><figcaption>slot 14</figcaption></figure>
</div>
<p class="sub">这三段是 Phase 2/3 的对照（原始人类视频 / Ego2Robot / Mitty），RoboTryOn 的视频见第 2 节。
本轮不做跨方法定量比较。</p>

<h2>6. 范围与限制</h2>
<div class="note">
<b>已完成</b>：官方 ①→②→③ 全流程、官方权重与配置、3 条 LIBERO-Ego 片段出片；
NaN 根因定位与修复；单变量对照（offload / 三卡切分 / 官方 diffusers 版本逐像素一致）。<br>
<b>不在范围</b>：Stage ④ 动作标注（IDM 只训练过 openarm_rh56f1 / rby1_wujihand2 / gr1_fourier，
Shadow Hand 无对应 encoder 行）；官方 demo 样本对照（数据集私有）；跨方法定量比较。<br>
<b>已知差异</b>：目标机器人是自渲染的 Shadow Hand（非 GR1）、内参为通用假设、单目输入。
</div>
<p class="sub" style="margin-top:22px">媒体全部使用相对路径，与 <code>docs/phase3_report/</code> 一起拷贝即可离线浏览。</p>
</body></html>"""
    html = html.replace("__CARDS__", "\n".join(cards))

    os.makedirs(DST, exist_ok=True)
    with open(os.path.join(DST, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    n = len(glob.glob(os.path.join(MEDIA, "*")))
    print("[html] %s  (%d media)" % (os.path.join(DST, "index.html"), n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
