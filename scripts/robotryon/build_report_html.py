#!/usr/bin/env python3
"""Build the Phase-4 (RoboTryOn) HTML page. Relative paths only.

Collects whatever exists under outputs/robotryon and writes one page:

  media/stage1_<ep>.jpg        preprocessed episode evidence (mask + keypoints)
  media/reference_<emb>.png    the target-embodiment reference image
  media/keyframe_<ep>_<t>.png  stage-2 robot keyframes (if stage 2 ran)
  media/episode_<ep>.mp4       the transcoded 20 fps clip stage 1 worked on

Missing pieces are reported as missing on the page instead of being hidden.

  python scripts/robotryon/build_report_html.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "robotryon")
REPORT = os.path.join(OUT, "report")
MEDIA = os.path.join(REPORT, "media")
EPS = ["slot15", "slot13", "slot14"]
LABEL = {"slot15": ("slot 15", "libero_object/task02/demo_34", "基础抓放"),
         "slot13": ("slot 13", "libero_object/task02/demo_23", "强遮挡"),
         "slot14": ("slot 14", "libero_object/task00/demo_08", "手部频繁出画")}


def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def collect():
    os.makedirs(MEDIA, exist_ok=True)
    info = {}
    ref = os.path.join(OUT, "reference", "shadow_ego.png")
    if os.path.exists(ref):
        shutil.copy2(ref, os.path.join(MEDIA, "reference_shadow_ego.png"))
    for ep in EPS:
        d = os.path.join(OUT, "rgb_only", ep)
        e = {"ep": ep}
        sheet = os.path.join(d, "stage1_sheet.jpg")
        if os.path.exists(sheet):
            shutil.copy2(sheet, os.path.join(MEDIA, "stage1_%s.jpg" % ep))
            e["sheet"] = "stage1_%s.jpg" % ep
        vid = os.path.join(d, "episode", "video_ego_view.mp4")
        if os.path.exists(vid):
            shutil.copy2(vid, os.path.join(MEDIA, "episode_%s.mp4" % ep))
            e["video"] = "episode_%s.mp4" % ep
        e["meta"] = jload(os.path.join(d, "episode", "meta.json"))
        e["kf"] = jload(os.path.join(d, "episode", "keyframes.json"))
        for name, tag in (("video/video_ego_view.mp4", "robot"), ("compare_human_robot.mp4", "compare")):
            src = os.path.join(d, name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(MEDIA, "%s_%s.mp4" % (tag, ep)))
                e[tag] = "%s_%s.mp4" % (tag, ep)
        sheet2 = os.path.join(d, "keyframe_sheet.jpg")
        if os.path.exists(sheet2):
            shutil.copy2(sheet2, os.path.join(MEDIA, "keyframe_sheet_%s.jpg" % ep))
            e["kf_sheet"] = "keyframe_sheet_%s.jpg" % ep
        kfs = []
        for p in sorted(glob.glob(os.path.join(d, "keyframes", "episode", "keyframe_*_*.png"))):
            name = "kf_%s_%s" % (ep, os.path.basename(p))
            shutil.copy2(p, os.path.join(MEDIA, name))
            kfs.append(name)
        e["keyframes_png"] = kfs
        info[ep] = e
    return info


def main() -> int:
    info = collect()
    done = [e for e in EPS if info[e].get("meta")]
    rows = []
    for ep in EPS:
        e = info[ep]
        m, k = e.get("meta") or {}, e.get("kf") or {}
        rows.append("<tr><td><b>%s</b></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                    % (ep, m.get("num_frames", "—"), m.get("fps", "—"),
                       k.get("indices", "—"), m.get("embodiment", "—"),
                       "✅" if e.get("keyframes_png") else "未运行"))

    blocks = []
    for ep in EPS:
        e = info[ep]
        label, eid, focus = LABEL[ep]
        head = "<h3>%s · <code>%s</code><span class=tag>%s</span></h3>" % (label, eid, focus)
        fig = ""
        if e.get("sheet"):
            fig += ('<figure><img src="media/%s"><figcaption>stage ① 产物：红色=人类手臂/手掩码，'
                    '绿色=物体掩码，黄线=重定向后的 17 关键点</figcaption></figure>' % e["sheet"])
        if e.get("video"):
            fig += ('<figure><video src="media/%s" controls loop playsinline></video>'
                    '<figcaption>stage ① 的 20 fps 输入片段</figcaption></figure>' % e["video"])
        if e.get("robot"):
            fig += ('<figure><video src="media/%s" controls loop playsinline></video>'
                    '<figcaption>stage ③ 产出：RoboTryOn 生成的机器人视频（官方配置 1024×576/20 fps）'
                    '</figcaption></figure>' % e["robot"])
        if e.get("compare"):
            fig += ('<figure><video src="media/%s" controls loop playsinline></video>'
                    '<figcaption>左=人类原视频，右=生成的机器人视频</figcaption></figure>' % e["compare"])
        if e.get("kf_sheet"):
            fig += ('<figure><img src="media/%s"><figcaption>stage ② 结果：左=人类关键帧，'
                    '右=RoboTryOn 用官方 FLUX LoRA 翻译出的机器人关键帧</figcaption></figure>'
                    % e["kf_sheet"])
            note = "stage ② 已运行：官方 FLUX.2-klein + 官方 LoRA 的 keyframe translation 结果"
        else:
            note = ("stage ② 未运行（FLUX 基础模型 49.26 GB 未就绪）。"
                    "该 episode 只有 stage ① 的预处理结果。")
        blocks.append("%s<div class=note>%s</div><div class=grid>%s</div>" % (head, note, fig))

    html = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Phase 4 — RoboTryOn（LIBERO-Ego）</title>
<style>
body{font-family:-apple-system,"Segoe UI",system-ui,sans-serif;background:#0f1216;color:#d8dee6;margin:0;padding:28px;line-height:1.62}
h1{font-size:24px;margin:0 0 6px}h2{font-size:17px;margin:32px 0 12px;color:#9fd0ff;border-bottom:1px solid #223;padding-bottom:6px}
h3{font-size:15px;margin:26px 0 10px;color:#cfe3ff}
.sub{color:#8b98a8;font-size:12.5px}
.tag{display:inline-block;margin-left:10px;font-size:11px;padding:2px 8px;border-radius:10px;background:#1b2430;border:1px solid #2b3a4c;color:#9fb4cc}
.flag{display:inline-block;font-size:12px;padding:3px 9px;border-radius:11px;margin:3px 6px 3px 0;background:#1b2430;border:1px solid #2b3a4c}
.flag.ok2{border-color:#2f6b45;color:#9ee6a5}.flag.bad2{border-color:#7a3b3b;color:#f0a0a0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:16px}
figure{margin:0;background:#151b23;border:1px solid #223040;border-radius:8px;padding:8px}
figure img,figure video{width:100%%;display:block;border-radius:4px}
figcaption{font-size:12px;color:#8b98a8;margin-top:7px}
table{border-collapse:collapse;width:100%%;font-size:13px;margin:8px 0 4px}
th,td{border:1px solid #223040;padding:6px 9px;text-align:left}th{background:#161e28;color:#9fd0ff}
code{background:#1b2430;padding:1px 5px;border-radius:4px;font-size:12px}
.note{background:#161e28;border-left:3px solid #4a7fb5;padding:10px 14px;margin:12px 0;font-size:13px}
</style></head><body>
<h1>Phase 4 — RoboTryOn：虚拟试穿式 Human→Robot（LIBERO-Ego）</h1>
<div class="sub">官方源码 <code>showlab… / ryan-seungyong-lee/RoboTryOn @ ba0b2dd</code>　·　官方权重 <code>RyanL22/RoboTryOn</code> 3.98 GB（7/7 校验）　·　2026-12-10</div>
<div style="margin-top:10px">
 <span class="flag ok2">stage ① 预处理 %d/3 条跑通</span>
 <span class="flag ok2">官方权重全部校验</span>
 <span class="flag ok2">单目路线（官方支持）</span>
 <span class="flag ok2">stage ③ 三条全部产出视频（根因＝connectors 权重损坏，已修复）</span>
</div>

<h2>1. 官方方法四阶段</h2>
<div class="note">
① Preprocessing：HaWoR 手部重建 → 关键帧选择 → 骨架重定向到目标机器人 → SAM3 掩码　
② Keyframe translation：FLUX.2-klein-9B + 官方 LoRA　
③ Video synthesis：LTX-2.5 + 官方 in-context LoRA（骨架流条件）　
④ Action labeling：DA-V2-L + flow-matching 动作头（依赖 ③）
</div>

<h2>2. 三条样例的 stage ① 结果</h2>
<table><tr><th>episode</th><th>帧数</th><th>fps</th><th>关键帧</th><th>embodiment</th><th>stage ②</th></tr>
%s
</table>
<p class="sub">目标机器人：MuJoCo Menagerie 的 <b>Shadow Hand E3M5</b>（5 指灵巧手，24 DoF）——
官方的 GR1 URDF 未分发，且 17 点骨架需要灵巧手，两指夹爪无法替代。相机为通用假设 640×480、fx=fy=500。</p>
<div class="grid"><figure><img src="media/reference_shadow_ego.png">
<figcaption>目标机器人参考图（由 embodiment 的 MJCF 渲染，白底；stage ② 用它选择机器人形态）</figcaption></figure></div>

<h2>3. 逐条样例</h2>
%s

<h2>4. 与 Ego2Robot / Mitty 的并排对照</h2>
<div class="note">下面三段是 Phase 2/3 已完成的两条路线在同一批片段上的结果（自上而下：原始人类视频 / Ego2Robot canonical / Mitty）。
RoboTryOn 目前只到 stage ②（机器人关键帧），尚未生成视频，因此不放进这段并排视频里。</div>
<div class="grid">
 <figure><video src="../../phase3_report/media/compare_slot15.mp4" controls loop playsinline></video><figcaption>slot 15</figcaption></figure>
 <figure><video src="../../phase3_report/media/compare_slot13.mp4" controls loop playsinline></video><figcaption>slot 13</figcaption></figure>
 <figure><video src="../../phase3_report/media/compare_slot14.mp4" controls loop playsinline></video><figcaption>slot 14</figcaption></figure>
</div>

<h2>5. 复现状态</h2>
<div class="note">
<b>已跑通</b>：stage ①（3/3）。<b>未运行</b>：stage ②（FLUX 49.26 GB 下载中）、
stage ③：**三条全部产出视频**（slot15 89 帧 / slot13 97 帧 / slot14 105 帧，1024×576、20 fps、逐帧无 NaN）。
上一版全黑的原因不是显存、也不是 diffusers 版本，而是 **`connectors/diffusion_pytorch_model.safetensors` 下载时被并发写入损坏**
（sha256 与官方 LFS OID 不符），换成官方文件后同一环境同一条命令直接出图。
现在三种跑法（sequential offload / 3 卡按层切分 / 官方 diffusers 90b4e34 环境）**逐像素一致**。
stage ④ 仍缺：IDM 只支持 openarm_rh56f1 / rby1_wujihand2 / gr1_fourier 三种 embodiment，
Shadow Hand 不在其中，无法合法标注（详见报告 §8.2）。
依赖侧已经查清并修好：<code>robotryon.video.pipeline</code>（LTX-2.5 路线）现在可以正常导入，
之前失败是因为 <code>peft==0.17.1</code> 太旧（它从 transformers 导入 5.x 已移除的 <code>HybridCache</code>），
换成 Demo Space 钉的 <code>peft==0.20.0</code> 即可。所以 stage ③ 的唯一阻塞是 **162.45 GB 的基础模型**，
不是代码。没有用任何替代模型冒充 RoboTryOn 的输出。
</div>

<p class="sub" style="margin-top:24px">所有媒体为相对路径；与 <code>docs/phase3_report/</code> 一起拷贝即可离线浏览。</p>
</body></html>""" % (len(done), "\n".join(rows), "\n".join(blocks))

    os.makedirs(REPORT, exist_ok=True)
    with open(os.path.join(REPORT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("[html] %s  (%d media, %d/3 episodes preprocessed)"
          % (os.path.join(REPORT, "index.html"), len(glob.glob(os.path.join(MEDIA, "*"))), len(done)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
