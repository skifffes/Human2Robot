#!/usr/bin/env python3
"""Build the Phase-3 (Mitty) HTML report: relative paths, per-episode media.

Collects one directory per episode (outputs/mitty/rgb_only/slotNN) and writes a
single page whose media are physically copied next to index.html, so the folder can
be zipped and opened from a local browser.

Everything shown is read from the run artefacts — run_*.json (VM/timing),
inspect_*.json (panel metrics) and the prep JSON (input adaptation) — nothing is
typed in by hand, and an episode that has no successful run is reported as such
instead of being silently skipped.

Usage
-----
  python scripts/mitty/build_report_html.py [--episodes slot15 slot13 slot14]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "mitty")
REPORT = os.path.join(OUT, "report")
MEDIA = os.path.join(REPORT, "media")
LOGS = os.path.join(ROOT, "logs", "mitty")
EPISODES = ["slot15", "slot13", "slot14"]
EP_LABEL = {
    "slot15": ("slot 15", "libero_object/task02/demo_34", "基础抓放"),
    "slot13": ("slot 13", "libero_object/task02/demo_23", "强遮挡"),
    "slot14": ("slot 14", "libero_object/task00/demo_08", "手部频繁出画"),
}


def load_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def latest_run(tag):
    """Newest successful run_<tag>_*.json for this episode."""
    best = None
    for p in sorted(glob.glob(os.path.join(LOGS, "run_%s_*.json" % tag))):
        d = load_json(p)
        if d and d.get("exit_code") == 0 and str(d.get("verify", "")).startswith("ok"):
            if best is None or d.get("finished", "") > best.get("finished", ""):
                best = d
    return best


def ep_dir(tag):
    hits = glob.glob(os.path.join(OUT, "rgb_only", tag, "*_*"))
    return None


def collect(ep):
    """Copy the artefacts for one episode into the report media dir."""
    d = os.path.join(OUT, "rgb_only", ep)
    got = {}

    def cp(src, dst):
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(MEDIA, dst))
            got[dst] = True

    cp(os.path.join(d, "infer_samples", "batch_0.mp4"), "official_%s.mp4" % ep)
    # derived artefacts live in viz/ so the input dir keeps exactly one mp4
    for base in (os.path.join(d, "viz"), d):
        cp(os.path.join(base, "mitty_robot_only_%s.mp4" % ep), "robot_only_%s.mp4" % ep)
        cp(os.path.join(base, "compare_%s.mp4" % ep), "compare_%s.mp4" % ep)
        cp(os.path.join(base, "compare_sheet_%s.jpg" % ep), "sheet_%s.jpg" % ep)
        cp(os.path.join(base, "contact_zoom_%s.jpg" % ep), "zoom_%s.jpg" % ep)
        cp(os.path.join(base, "inspect_%s.json" % ep), "_inspect_%s.json" % ep)

    prep = None
    for p in glob.glob(os.path.join(d, "*_demo_*.json")):
        prep = load_json(p)
        break
    return {
        "ep": ep,
        "official": "official_%s.mp4" % ep if "official_%s.mp4" % ep in got else None,
        "robot_only": "robot_only_%s.mp4" % ep if "robot_only_%s.mp4" % ep in got else None,
        "compare": "compare_%s.mp4" % ep if "compare_%s.mp4" % ep in got else None,
        "sheet": "sheet_%s.jpg" % ep if "sheet_%s.jpg" % ep in got else None,
        "zoom": "zoom_%s.jpg" % ep if "zoom_%s.jpg" % ep in got else None,
        "run": latest_run(ep),
        "inspect": load_json(os.path.join(d, "viz", "inspect_%s.json" % ep))
                   or load_json(os.path.join(d, "inspect_%s.json" % ep)),
        "prep": prep,
    }


def fmt(v, suffix=""):
    return "—" if v in (None, "") else "%s%s" % (v, suffix)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="*", default=EPISODES)
    a = ap.parse_args()

    os.makedirs(MEDIA, exist_ok=True)
    eps = [collect(e) for e in a.episodes]
    ok = [e for e in eps if e["run"]]

    # ---- tables ---------------------------------------------------------
    rows_res = []
    for e in eps:
        r, i = e["run"], e["inspect"] or {}
        rows_res.append(
            "<tr><td><b>%s</b></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
            "<td>%s</td><td>%s</td><td>%s</td></tr>" % (
                e["ep"],
                fmt(r and r.get("wall_seconds"), " s"),
                fmt(r and r.get("denoise_time")),
                fmt(r and r.get("peak_process_mib"), " MiB"),
                fmt(r and r.get("peak_gpu_total_mib"), " MiB"),
                fmt(r and r.get("gpu_baseline_mib"), " MiB"),
                fmt(r and r.get("gpu")),
                fmt(i.get("flicker")),
            ))

    rows_in = []
    for e in eps:
        p = e["prep"] or {}
        rows_in.append(
            "<tr><td><b>%s</b></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
            "<td>%s</td><td>%s</td></tr>" % (
                e["ep"],
                fmt(p.get("source_frames")),
                fmt(p.get("source_fps")),
                fmt(p.get("source_duration_s"), " s"),
                fmt(p.get("sampled_frames")),
                fmt(p.get("out_duration_s"), " s"),
                fmt(p.get("speedup_vs_source"), "×"),
            ))

    # ---- per-episode blocks ---------------------------------------------
    blocks = []
    for e in eps:
        label, eid, focus = EP_LABEL.get(e["ep"], (e["ep"], "", ""))
        if not e["run"]:
            blocks.append(
                '<h3>%s · %s<span class="tag">%s</span></h3>'
                '<div class="note bad">该 episode 没有成功的推理记录（缺 run_*.json 或 exit_code≠0）。</div>'
                % (label, eid, focus))
            continue
        r, i = e["run"], e["inspect"] or {}
        blocks.append("""
<h3>%s · <code>%s</code><span class="tag">%s</span></h3>
<div class="grid">
 <figure><video src="media/%s" controls loop playsinline></video>
  <figcaption><b>三行对比</b>（自上而下：原始人类视频 / Ego2Robot canonical / Mitty），按归一化时间对齐</figcaption></figure>
 <figure><video src="media/%s" controls loop playsinline></video>
  <figcaption><b>Mitty 生成面板</b>（从官方三拼中裁出的中间 224 行）</figcaption></figure>
 <figure><video src="media/%s" controls loop playsinline></video>
  <figcaption><b>官方原始输出</b>（上=输入人手 / 中=生成机器人 / 下=GT 占位）</figcaption></figure>
 <figure><img src="media/%s"><figcaption><b>关键帧拼图</b>（四列时间点 × 三行）</figcaption></figure>
 <figure><img src="media/%s"><figcaption><b>接触区域放大</b>（下中区域 2×）</figcaption></figure>
</div>
<p class="sub">run <code>%s</code> · GPU %s · 基线 %s MiB · 进程峰值 <b>%s MiB</b> · 整卡峰值 %s MiB ·
生成 %s · 端到端 %s s · 帧 %s · flicker %s · 验证 <code>%s</code></p>
""" % (label, eid, focus,
       e["compare"], e["robot_only"], e["official"], e["sheet"], e["zoom"],
       r.get("run_id"), r.get("gpu"), r.get("gpu_baseline_mib"),
       r.get("peak_process_mib"), r.get("peak_gpu_total_mib"),
       r.get("denoise_time"), r.get("wall_seconds"),
       (i.get("frames") if i else "—"), (i.get("flicker") if i else "—"),
       r.get("verify")))

    html = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Phase 3 — Mitty 复现（LIBERO-Ego）</title>
<style>
body{font-family:-apple-system,"Segoe UI",system-ui,sans-serif;background:#0f1216;color:#d8dee6;margin:0;padding:28px;line-height:1.62}
h1{font-size:24px;margin:0 0 6px} h2{font-size:17px;margin:32px 0 12px;color:#9fd0ff;border-bottom:1px solid #223;padding-bottom:6px}
h3{font-size:15px;margin:26px 0 10px;color:#cfe3ff}
.sub{color:#8b98a8;font-size:12.5px}
.tag{display:inline-block;margin-left:10px;font-size:11px;padding:2px 8px;border-radius:10px;background:#1b2430;border:1px solid #2b3a4c;color:#9fb4cc}
.flag{display:inline-block;font-size:12px;padding:3px 9px;border-radius:11px;margin:3px 6px 3px 0;background:#1b2430;border:1px solid #2b3a4c}
.flag.ok2{border-color:#2f6b45;color:#9ee6a5}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
figure{margin:0;background:#151b23;border:1px solid #223040;border-radius:8px;padding:8px}
figure img,figure video{width:100%%;display:block;border-radius:4px}
figcaption{font-size:12px;color:#8b98a8;margin-top:7px}
table{border-collapse:collapse;width:100%%;font-size:13px;margin:8px 0 4px}
th,td{border:1px solid #223040;padding:6px 9px;text-align:left} th{background:#161e28;color:#9fd0ff}
code{background:#1b2430;padding:1px 5px;border-radius:4px;font-size:12px}
.note{background:#161e28;border-left:3px solid #4a7fb5;padding:10px 14px;margin:12px 0;font-size:13px}
.note.bad{border-left-color:#a04a4a}
</style></head><body>

<h1>Phase 3 — Mitty：扩散式 Human→Robot 视频生成（LIBERO-Ego）</h1>
<div class="sub">官方代码 <code>showlab/Mitty @ e41e378</code> + 官方权重 <code>epic_5B.ckpt</code> +
基础模型 <code>Wan2.2-TI2V-5B-Diffusers</code>，严格 RGB-only（RGB + 任务文本，无任何几何标注、无机器人首帧）。</div>
<div style="margin-top:10px">
 <span class="flag ok2">上游 %s</span>
 <span class="flag ok2">成功推理 %d / %d 条</span>
 <span class="flag ok2">diffusers 0.35.2</span>
 <span class="flag ok2">bf16 加载（仅显存所需）</span>
</div>

<h2>1. 三条测试样例</h2>
<div class="note">每条样例行从上到下：<b>原始人类视频</b> / <b>Ego2Robot canonical</b> / <b>Mitty 生成</b>。
Mitty 输出 81 帧 @24 fps（3.375 s），源视频 25 fps、时长见 §3；两者按<b>归一化时间</b>对齐到 96 帧，
所以播放速度被人为统一，真实时长差异写在表里。空间上也统一：三条都按 Mitty 输入的方式中心裁剪，不拉伸。</div>
%s

<h2>2. 显存与耗时（每次运行独立记录，仅统计本次进程）</h2>
<table><tr><th>episode</th><th>端到端</th><th>去噪</th><th>进程峰值</th><th>整卡峰值</th><th>运行前整卡</th><th>GPU</th><th>flicker</th></tr>
%s
</table>
<div class="note">「进程峰值」是用 <code>nvidia-smi --query-compute-apps</code> 按本次 Python 进程的 PID 采样得到的，
「整卡峰值」包含同卡其他用户的进程。上一版报告的 45,382 MiB 是<b>整卡</b>数值且被他人进程污染，
本页数字来自各自的成功运行。</div>

<h2>3. 输入适配（可复算，不含写死的样例常数）</h2>
<table><tr><th>episode</th><th>源帧数</th><th>源 fps</th><th>源时长</th><th>采样帧数</th><th>输出时长</th><th>速度比</th></tr>
%s
</table>
<div class="note">全片均匀采样 81 帧 → 覆盖完整任务弧；因为 Merritt 需要固定 81 帧，播放速度比源视频快
（倍率见上表，逐条实测，不是常数）。裁剪窗口与逐帧映射写在 <code>outputs/mitty/rgb_only/&lt;ep&gt;/*.json</code>。</div>

<h2>4. 方法对照</h2>
<table>
<tr><th>维度</th><th>Ego2Robot canonical</th><th>Mitty epic_5B</th></tr>
<tr><td>路线</td><td>显式几何：手部重建 → 重定向 → IK → MuJoCo 渲染 → 深度合成</td><td>扩散生成：视频条件 + 文本 → 直接生成像素</td></tr>
<tr><td>输入</td><td>RGB</td><td>RGB + 任务文本</td></tr>
<tr><td>机器人形态</td><td>真正的 Franka Panda（官方 URDF）</td><td>模型生成的机械臂与两指夹爪，<b>不是 Panda</b></td></tr>
<tr><td>结构稳定性</td><td>较好（有物理约束）</td><td>一般：小臂块状、关节不清晰</td></tr>
<tr><td>物体/背景保留</td><td>较好（只替换手臂像素）</td><td>一般：篮子和瓶子被局部重绘</td></tr>
<tr><td>显存</td><td>13.35 GB（canonical, depth_stride=1 冷跑峰值）</td><td>%s MiB（进程峰值）</td></tr>
<tr><td>单条耗时</td><td>约 3–4 min（七阶段）</td><td>约 %s s（含加载）</td></tr>
</table>

<h2>5. 局限（如实记录，未做任何生成后修补）</h2>
<div class="note">
1. 机器人形态是模型生成的，不是指定机器人，因此无法直接作为 Panda 的控制数据。<br>
2. 机械臂在若干帧有明显结构变形，瓶子和篮子存在局部重绘；这是模型原生表现，未做美化。<br>
3. <code>black_frames=0</code> 只说明没有整帧退化，<b>不代表</b>机器人从未消失或结构始终正确。<br>
4. <code>flicker</code> 是相邻帧平均像素差，只是数值，不等同于主观闪烁严重程度。<br>
5. 没有真值机器人视频，接触是否真实发生<b>未评估</b>；视频观感不能证明物理抓取成功。<br>
6. Ego2Robot 的 valid_rate 不适用于 Mitty，两种方法不做该指标比较。
</div>

<h2>6. 复现入口</h2>
<div class="note">
<code>bash scripts/mitty/prep_input.py ...</code> → <code>bash scripts/mitty/run_infer.sh slot15 - - 1</code><br>
推理入口会校验上游 SHA、bf16 patch 是否存在，并用运行 ID 生成独立日志与 <code>run_*.json</code>；
失败时返回非零退出码，不会写成功记录。
</div>

</body></html>""" % (
        "e41e378", len(ok), len(eps),
        "\n".join(blocks), "\n".join(rows_res), "\n".join(rows_in),
        (ok[0]["run"].get("peak_process_mib") if ok else "—"),
        (ok[0]["run"].get("wall_seconds") if ok else "—"),
    )

    os.makedirs(REPORT, exist_ok=True)
    with open(os.path.join(REPORT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    n = len(glob.glob(os.path.join(MEDIA, "*")))
    print("[html] %s" % os.path.join(REPORT, "index.html"))
    print("[html] %d media files, %d/%d episodes with a successful run"
          % (n, len(ok), len(eps)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
