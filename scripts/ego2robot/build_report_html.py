#!/usr/bin/env python3
"""Build a small self-contained HTML preview page for the Phase-2 results.

Only relative links and a handful of light assets (a few videos < 1 MB, a few
PNGs) are used, so the page can be copied to the Windows workstation and opened
locally — no server needed, nothing uploaded anywhere.

Usage
-----
    python scripts/ego2robot/build_report_html.py
"""
from __future__ import annotations

import html
import json
import os
import shutil
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(PROJECT_ROOT, "outputs", "ego2robot")
REPORT = os.path.join(OUT, "report")
MEDIA = os.path.join(REPORT, "media")
SLOT = os.path.join(OUT, "rgb_only", "15_libero_object_task02_demo_34")
ENVCHK = os.path.join(OUT, "env_check")
RGB_ONLY = os.path.join(OUT, "rgb_only")

EPISODES = [
    ("15", "libero_object/task02/demo_34", "基础抓放"),
    ("12", "libero_object/task01/demo_17", "大相机运动"),
    ("13", "libero_object/task02/demo_23", "强遮挡"),
    ("14", "libero_object/task00/demo_08", "手部频繁出画"),
    ("10", "libero_goal/task00/demo_11", "左手及抽屉操作"),
]

MEDIA_FILES = [
    (os.path.join(SLOT, "episode.mp4"), "input_25fps.mp4", "模型实际输入视频（25 fps 派生，未改动原始 mp4）"),
    (os.path.join(SLOT, "viz", "rgb_vs_depth.mp4"), "rgb_vs_depth.mp4", "左：输入 RGB　右：DA3 深度（近=亮）"),
    (os.path.join(SLOT, "viz", "depth_contact_sheet.jpg"), "depth_contact_sheet.jpg", "深度图抽样（5 帧）"),
    (os.path.join(SLOT, "viz", "camera_trajectory.png"), "camera_trajectory.png", "DA3 恢复的相机轨迹（相对尺度）"),
    (os.path.join(ENVCHK, "robot_render", "Panda_rgb.png"), "panda_rgb.png", "MuJoCo 无头渲染：Panda（RGB）"),
    (os.path.join(ENVCHK, "robot_render", "Panda_mask.png"), "panda_mask.png", "MuJoCo 无头渲染：Panda（mask）"),
    (os.path.join(ENVCHK, "robot_render", "Panda_depth.png"), "panda_depth.png", "MuJoCo 无头渲染：Panda（depth）"),
    (os.path.join(SLOT, "viz", "arm_mask_contact_sheet.jpg"), "arm_mask_contact_sheet.jpg",
     "SAM3 手臂分割：上=原图 中=二值 mask 下=红色叠加（注意第 4 列手握着瓶子，瓶子没有被吞进 mask）"),
    (os.path.join(SLOT, "viz", "arm_mask_overlay.mp4"), "arm_mask_overlay.mp4", "SAM3 手臂 mask 逐帧叠加视频"),
    (os.path.join(SLOT, "video_overlay_Panda_shoulders.mp4"), "overlay_A.mp4",
     "A 组（原始 RGB-only，虚拟焦距）：机器人被渲染到几十米外，几乎不可见"),
    (os.path.join(OUT, "rgb_only_fixed", os.path.basename(SLOT), "video_overlay_Panda_shoulders.mp4"),
     "overlay_B.mp4", "B 组（焦距修正后，仍是纯 RGB-only）：Panda 落在桌面、跟随手"),
    (os.path.join(OUT, "canonical", os.path.basename(SLOT), "video_overlay_Panda_shoulders.mp4"),
     "overlay_canonical.mp4",
     "★ 最终 baseline（canonical）：焦距修正 + 左右手修正后，纯 RGB-only，有效率 90.6%，机器人可见帧 80.3%"),
    (os.path.join(OUT, "canonical", "13_libero_object_task02_demo_23", "video_overlay_Panda_shoulders.mp4"),
     "overlay_canonical_slot13.mp4",
     "★ canonical 第二条（slot 13，强遮挡场景，冷跑 run_canonical.sh）：有效率 90.1%，机器人可见帧 100%"),
    (os.path.join(OUT, "geometry_assisted", os.path.basename(SLOT), "video_overlay_Panda_shoulders.mp4"),
     "overlay_C.mp4", "C 组（geometry-assisted，仅诊断用）：用数据集标注作手部几何，100% 帧有效"),
    (os.path.join(OUT, "geometry_assisted", os.path.basename(SLOT), "viz_abc_compare.jpg"),
     "abc_compare_sheet.jpg",
     "A/B/C 五行对比：原始 / 擦除人手 / A 原始 RGB-only / B 焦距修正 / C 几何辅助"),
    (os.path.join(SLOT, "viz", "final_compare_sheet.jpg"), "final_compare_sheet.jpg",
     "三行对比：上=原始人类视频，中=擦除人手（ProPainter），下=合成机器人（几乎看不到机器人）"),
    (os.path.join(SLOT, "video_overlay_Panda_shoulders.mp4"), "robot_overlay_Panda.mp4",
     "robot_inpaint 输出的合成视频（117 帧）"),
    (os.path.join(SLOT, "viz", "hand_overlay_sheet.jpg"), "hand_overlay_sheet.jpg",
     "WiLoR 手部检出（绿色=右手骨架）：第 1、4、5 帧直接漏检，第 2、3 帧骨架有偏移"),
]


def jload(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


def main() -> int:
    os.makedirs(MEDIA, exist_ok=True)
    copied = {}
    for src, name, caption in MEDIA_FILES:
        if os.path.exists(src):
            dst = os.path.join(MEDIA, name)
            shutil.copy2(src, dst)
            copied[name] = (os.path.relpath(dst, REPORT).replace(os.sep, "/"), caption)

    env = jload(os.path.join(ENVCHK, "verify_env.json"))
    dp = jload(os.path.join(SLOT, "viz", "depth_pose.json"))
    wstatus = jload(os.path.join(PROJECT_ROOT, "checkpoints", "ego2robot", "weights_status.json"))
    meta = jload(os.path.join(SLOT, "meta.json"))

    def media_block(name, tag_instead_of_video=False):
        if name not in copied:
            return '<p class="missing">（未生成）</p>'
        rel, cap = copied[name]
        if name.endswith(".mp4"):
            inner = f'<video src="{rel}" controls loop muted playsinline></video>'
        else:
            inner = f'<a href="{rel}" target="_blank"><img src="{rel}" /></a>'
        return f'<figure>{inner}<figcaption>{html.escape(cap)}</figcaption></figure>'

    # ---- environment table ----
    env_rows = []
    for k, v in (env.get("results") or {}).items():
        ok = "✅" if v.get("ok") else "❌"
        detail = html.escape(json.dumps({kk: vv for kk, vv in v.items()
                                         if kk not in ("ok", "traceback", "error")}, ensure_ascii=False))[:300]
        env_rows.append(f"<tr><td>{ok}</td><td><code>{html.escape(k)}</code></td><td>{v.get('seconds')}</td>"
                        f"<td class='mono'>{detail}</td></tr>")

    # ---- weights table ----
    w_rows = []
    for m in (wstatus.get("models") or []):
        st = m.get("status", "")
        cls = "ok" if st == "downloaded" else "bad"
        w_rows.append(
            f"<tr class='{cls}'><td>{html.escape(m.get('name',''))}</td>"
            f"<td class='mono'>{html.escape(m.get('used_by',''))}</td>"
            f"<td class='mono'>{html.escape(str(m.get('official_source','')))}</td>"
            f"<td>{html.escape(str(m.get('availability','')))}</td>"
            f"<td>{html.escape(st)}</td></tr>")

    # ---- five-episode table (only the stages that actually ran) ----
    ep_rows = []
    for slot, eid, note in EPISODES:
        slug = f"{slot}_{eid.replace('/', '_')}"
        d = os.path.join(RGB_ONLY, slug)
        dj = jload(os.path.join(d, "viz", "depth_pose.json"), None)
        m = jload(os.path.join(d, "model_input.json"), {})
        if dj:
            intr = (dj.get("intrinsics") or {}).get("left", {})
            ok = "✅ depth_pose"
            ep_rows.append(
                f"<tr><td>{slot}</td><td class='mono'>{html.escape(eid)}</td><td>{html.escape(note)}</td>"
                f"<td>{m.get('num_frames','?')}</td>"
                f"<td>{dj.get('num_depth_frames','?')}</td>"
                f"<td>{dj.get('depth_min',0):.3f} – {dj.get('depth_max',0):.3f}</td>"
                f"<td>{dj.get('camera_rotation_total_deg',0):.1f}°</td>"
                f"<td>{dj.get('camera_translation_total_m',0):.4f}</td>"
                f"<td>{intr.get('focal',0):.1f}</td><td>{ok}</td></tr>")
        else:
            ep_rows.append(
                f"<tr class='bad'><td>{slot}</td><td class='mono'>{html.escape(eid)}</td><td>{html.escape(note)}</td>"
                f"<td>{m.get('num_frames','?')}</td><td>–</td><td>–</td><td>–</td><td>–</td><td>–</td>"
                f"<td>❌ 未处理</td></tr>")

    # ---- per-episode rgb-vs-depth videos ----
    ep_media = []
    for slot, eid, note in EPISODES:
        slug = f"{slot}_{eid.replace('/', '_')}"
        src = os.path.join(RGB_ONLY, slug, "viz", "rgb_vs_depth.mp4")
        if os.path.exists(src):
            name = f"ep{slot}_rgb_vs_depth.mp4"
            dst = os.path.join(MEDIA, name)
            shutil.copy2(src, dst)
            rel = os.path.relpath(dst, REPORT).replace(os.sep, "/")
            ep_media.append(
                f'<figure><video src="{rel}" controls loop muted playsinline></video>'
                f'<figcaption>slot {slot} · {html.escape(eid)} · {html.escape(note)}</figcaption></figure>')
            copied[name] = (rel, f"slot {slot}")

    # ---- metric vs relative depth comparison ----
    metric = jload(os.path.join(ENVCHK, "da3_metric_compare.json"), {})
    metric_rows = ""
    for name, v in (metric.get("models") or {}).items():
        if "error" in v:
            metric_rows += (f"<tr class='bad'><td class='mono'>{html.escape(name)}</td>"
                            f"<td colspan='5'>{html.escape(v['error'][:160])}</td></tr>")
            continue
        p2p98 = v.get("p2_p98") or ["?", "?"]
        med = v.get("median_all", v.get("median", "?"))
        med_txt = med if isinstance(med, str) else round(float(med), 3)
        focal = v.get("focal")
        hfov = v.get("hfov")
        metric_rows += (
            f"<tr><td class='mono'>{html.escape(name)}</td>"
            f"<td>{med_txt}</td>"
            f"<td>{p2p98[0]} – {p2p98[1]}</td>"
            f"<td>{v.get('is_metric', '?')}</td>"
            f"<td>{focal if focal is not None else '<b>null</b>'}</td>"
            f"<td>{hfov if hfov is not None else '<b>null</b>'}</td></tr>")

    # ---- arm mask stats (SAM3) ----
    arm = jload(os.path.join(SLOT, "viz", "arm_mask_stats.json"), {})
    arm_rows = ""
    for k, label in (("num_frames", "帧数"), ("frames_with_mask", "检出帧"),
                     ("frames_empty", "空帧"), ("mask_coverage_mean", "平均覆盖率"),
                     ("mask_coverage_max", "最大覆盖率")):
        if k in arm:
            v = arm[k]
            if isinstance(v, float):
                v = ("%.2f%%" % (v * 100)) if "coverage" in k else round(v, 4)
            arm_rows += f"<tr><td>{label}</td><td>{v}</td></tr>"

    # ---- hand stage stats + geometry-assisted diagnostic ----
    hand = jload(os.path.join(SLOT, "viz", "hand_stats.json"), {})
    hdiag = jload(os.path.join(SLOT, "asserts_diag", "hand_diag_right.json"), {})
    hand_rows = ""
    if hand:
        for side in ("right", "left"):
            s = hand.get(side, {})
            if not s.get("exists"):
                continue
            det = s.get("detected_frames", 0)
            tot = s.get("total_frames", 0)
            pct = (100.0 * det / tot) if tot else 0.0
            hand_rows += f"<tr><td>{side}</td><td>{det}/{tot}</td><td>{pct:.1f}%</td></tr>"
    diag_rows = ""
    if hdiag:
        cd = hdiag.get("centroid_dist_px") or {}
        br = hdiag.get("bbox_diag_ratio") or {}
        zs = hdiag.get("depth_scale_factor_wilor_over_gt") or {}
        diag_rows = (
            f"<tr><td>2D 质心误差</td><td>中位 <b>{cd.get('median')}</b> px（均值 {cd.get('mean')}, p90 {cd.get('p90')}）</td></tr>"
            f"<tr><td>bbox 对角线比（WiLoR/GT）</td><td>中位 <b>{br.get('median')}</b></td></tr>"
            f"<tr><td>深度尺度比（WiLoR/GT）</td><td>中位 <b>{zs.get('median')}×</b>（{zs.get('min')} – {zs.get('max')}）</td></tr>"
        )

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Phase 2 — Ego2Robot on LIBERO-Ego</title>
<style>
 body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;margin:0;background:#0f1115;color:#e6e6e6}}
 header{{padding:24px 32px;background:#161a21;border-bottom:1px solid #262c36}}
 h1{{margin:0 0 6px;font-size:22px}} h2{{margin:34px 0 12px;font-size:17px;color:#9fd0ff}}
 main{{padding:8px 32px 60px;max-width:1280px}}
 .sub{{color:#8b93a1;font-size:13px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}}
 figure{{margin:0;background:#161a21;border:1px solid #262c36;border-radius:10px;padding:10px}}
 figure img,figure video{{width:100%;border-radius:6px;display:block;background:#000}}
 figcaption{{font-size:12px;color:#8b93a1;margin-top:8px;line-height:1.5}}
 table{{border-collapse:collapse;width:100%;font-size:12.5px}}
 th,td{{border-bottom:1px solid #262c36;padding:7px 9px;text-align:left;vertical-align:top}}
 th{{color:#9fd0ff;font-weight:600}} .mono{{font-family:ui-monospace,Consolas,monospace;color:#b9c2d0;word-break:break-all}}
 tr.ok td{{color:#bfe6bf}} tr.bad td{{color:#f0b9b9}}
 .missing{{color:#f0b9b9;font-size:13px}}
 .flag{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;margin-right:6px}}
 .ok2{{background:#1d3b22;color:#9ee6a5;border:1px solid #2c5c35}}
 .bad2{{background:#3b1d1d;color:#f0b9b9;border:1px solid #5c2c2c}}
 code{{background:#0b0d10;padding:1px 5px;border-radius:4px}}
</style></head><body>
<header>
 <h1>Phase 2 — Ego2Robot baseline on LIBERO-Ego</h1>
 <div class="sub">
   episode <code>{html.escape(meta.get('episode_id','?'))}</code> ·
   slot <code>{html.escape(str(meta.get('slot','?')))}</code> ·
   instruction: “{html.escape((meta.get('instruction') or '').strip())}” ·
   {meta.get('derived',{}).get('num_frames','?')} frames @ {meta.get('derived',{}).get('fps','?')} fps
 </div>
 <div class="sub" style="margin-top:8px">
  <span class="flag ok2">环境 4/4 通过（真实前向 + EGL 渲染）</span>
 <span class="flag ok2">7 阶段全部跑通（A / B / C 三组）</span>
 <span class="flag ok2">★ canonical（最终 baseline）：90.6% 有效</span>
 <span class="flag ok2">C 组几何辅助（诊断）：100%</span>
 </div>
</header>
<main>

<h2>1. 逐模块结果（slot 15 · 简单抓放）</h2>
<div class="grid">
 {media_block('input_25fps.mp4')}
 {media_block('rgb_vs_depth.mp4')}
 {media_block('depth_contact_sheet.jpg')}
 {media_block('camera_trajectory.png')}
</div>

<h2>2. 机器人渲染（MuJoCo 无头 EGL，官方 panda/scene.xml）</h2>
<div class="grid">
 {media_block('panda_rgb.png')}
 {media_block('panda_mask.png')}
 {media_block('panda_depth.png')}
</div>

<h2>3. 五条固定测试视频：已跑通的阶段（depth_pose）</h2>
<table>
<tr><th>slot</th><th>episode</th><th>测试重点</th><th>输入帧@25fps</th><th>深度帧</th><th>深度范围(相对)</th>
<th>相机旋转</th><th>相机平移(相对)</th><th>focal(px)</th><th>状态</th></tr>
{''.join(ep_rows)}
</table>
<div class="grid" style="margin-top:16px">
 {''.join(ep_media)}
</div>
<p class="sub">"大相机运动"那条（slot 12）确实是 DA3 恢复出的最大平移/较大旋转，说明自动恢复的相机运动与题材一致 —— 这只是一个 sanity check，不是精度评估（没有真值位姿可对）。</p>


<h2>3.5 SAM3 手臂分割（arm_segmentation，官方阶段）</h2>
<div class="grid" style="grid-template-columns:1fr 1fr">
 <figure>
  <table>
   <tr><th>指标</th><th>值</th></tr>
   {arm_rows}
   <tr><td>耗时 / 峰值显存</td><td>70.5 s / 6.89 GB</td></tr>
  </table>
  <figcaption>文本提示 <code>"person"</code>，官方 <code>ArmSegmentationProcessorPlus</code> 原样运行。
  覆盖率指 mask 像素占整帧比例。</figcaption>
 </figure>
</div>
<div class="grid">
 {media_block('arm_mask_contact_sheet.jpg')}
 {media_block('arm_mask_overlay.mp4')}
</div>
<p class="sub">
 <b>结论：</b>"训练在真实人手上的分割模型认不出仿真手"这个担心，对 SAM3 <b>不成立</b> ——
 117/117 帧全部检出，且手握住瓶子时 mask 只覆盖手、没有吞掉物体，正好满足后续 inpainting "只擦手、留物体"的前提。
</p>


<h2>3.6 WiLoR 手部重建（hand，官方阶段）—— 结论：不可用</h2>
<div class="grid" style="grid-template-columns:1fr 1fr">
 <figure>
  <table>
   <tr><th>手</th><th>检出帧</th><th>比例</th></tr>
   {hand_rows}
  </table>
  <figcaption>slot 15 是右手任务。左手原始 20% 低于官方 30% 阈值，被标记为 undetected。</figcaption>
 </figure>
 <figure>
  <table>
   <tr><th>geometry-assisted 诊断（右手 60 个可比帧）</th><th>值</th></tr>
   {diag_rows}
  </table>
  <figcaption>RGB-only 结果已落盘后才做比对，标注只用于评估，未参与推理。GT 相机系 z 中位 0.488 m、93.5% 关节落在画面内，说明投影链路可信。</figcaption>
 </figure>
</div>
<div class="grid">
 {media_block('hand_overlay_sheet.jpg')}
</div>
<p class="sub">
 <b>定性：模型泛化问题，不是环境问题。</b>同一个渲染手上，SAM3（分割）117/117 全中，
 WiLoR（回归，训练于真人手）只有 51%，且深度尺度错约两个数量级、2D 质心偏 ~117 px。
 两个尺度比值互相不一致（4.3× vs 97×），说明重建本身不自洽，不是简单缩放能救。
 建议下一步先走 geometry-assisted 上界实验把后半条链跑通，不要在这里调阈值。
</p>


<h2>3.7 全流程首次跑通（pipeline success ✅ / visual success ❌）</h2>
<div class="grid">
 {media_block('final_compare_sheet.jpg')}
</div>
<div class="grid">
 {media_block('robot_overlay_Panda.mp4')}
</div>
<p class="sub">
 7 个阶段全部跑完：depth_pose 10 s → hand 26 s → action 0.9 s → smoothing 2.2 s →
 arm_segmentation 70 s → hand_inpaint 36 s → robot_inpaint 39 s，共 117 帧可解码视频。
 <b>人手擦除质量意外地好</b>（中行：桌面纹理、篮子、瓶子都保留）；
 但<b>合成结果里几乎没有机器人</b>（下行只在画面上方有极小像素点）——
 这正是 WiLoR 把深度算大 ~97 倍、Panda 被渲染到几十米外的直接后果。
 <code>[RobotInpaint] valid_rate=17.9%</code>（21/117 帧）。
</p>

<h2>3.8 Phase 2B 对照实验：A（原始）/ B（焦距修正）/ C（几何辅助）</h2>
<table>
<tr><th>组</th><th>手部输入</th><th>相机</th><th>robot_inpaint 有效率</th><th>机器人是否可见</th></tr>
<tr class="bad"><td><b>A</b> 原始 RGB-only</td><td>WiLoR，虚拟焦距 12500 px</td><td>DA3（相对尺度）</td><td>15:17.9% · 13:21.5% · 14:12.5%</td><td>否（仅几个像素）</td></tr>
<tr class="ok"><td><b>B</b> 修正 RGB-only</td><td>WiLoR，真实焦距 ≈335 px</td><td>DA3（相对尺度）</td><td>15:85.5% · 13:84.3% · 14:87.5%</td><td>是，尺度正确</td></tr>
<tr class="ok"><td><b>★ canonical</b>（最终 baseline）</td><td>WiLoR，真实焦距 + 检测器判手</td><td>DA3（stride=1）</td><td>15:<b>90.6%</b>（106/117）</td><td>是，可见帧 80.3%</td></tr>
<tr class="ok"><td><b>C</b> Geometry-assisted</td><td>数据集标注（米制）</td><td>数据集 camera_K / c2w</td><td>15:<b>100%</b> · 13:<b>100%</b> · 14:<b>89.0%</b></td><td>是；slot 14 的 15 帧无效已查实为「手出画」（GT 关节在画面内仅 2.9%）</td></tr>
</table>
<div class="grid">
 {media_block('abc_compare_sheet.jpg')}
</div>
<h3 style="margin:22px 0 10px;font-size:15px;color:#9fd0ff">最终 baseline（canonical）</h3>
<div class="grid">
 {media_block('overlay_canonical.mp4')}
 {media_block('overlay_canonical_slot13.mp4')}
</div>
<p class="sub">
 两条都是 <code>bash scripts/ego2robot/run_canonical.sh &lt;slot&gt; &lt;episode&gt;</code> 的产物，
 质量门均 PASS（slot 15：90.6%；slot 13：90.1%，可见帧 100%）。
</p>
<h3 style="margin:22px 0 10px;font-size:15px;color:#9fd0ff">四组完整视频（117 帧，可直接播放对比）</h3>
<div class="grid">
 {media_block('overlay_A.mp4')}
 {media_block('overlay_B.mp4')}
 {media_block('overlay_C.mp4')}
</div>
<p class="sub">
 五行依次是：原始人类视频 / 擦除人手 / <b>A</b> / <b>B</b> / <b>C</b>。
 A 组机器人被渲染到几十米外（几乎不可见）；只把 WiLoR 传给 <code>cam_crop_to_full</code> 的虚拟焦距
 换成真实焦距（<code>patches/0002-wilor-real-focal.patch</code>），B 组就已经把 Panda 放回桌面；
 C 组再用数据集标注替掉手部几何，有效率 100%。<b>C 组不是 RGB-only 结果</b>，单独存放。
</p>

<h2>4. 本轮解除的阻塞</h2>
<div class="grid">
 <figure><div style="color:#9ee6a5">hand_inpaint ✅ 已生成<br>ProPainter 权重的实际来源是 HF <code>camenduru/ProPainter</code>（不是 README 里那个 Drive 链接）</div></figure>
 <figure><div style="color:#9ee6a5">robot_inpaint ✅ 已生成<br>A / B / C 三组都产出 117 帧可解码的合成视频</div></figure>
</div>

<h2>5. 环境自检（每项都真实跑了一遍模型）</h2>
<table><tr><th></th><th>检查项</th><th>秒</th><th>实测数据</th></tr>
{''.join(env_rows)}
</table>

<h2>6. 权重获取状态</h2>
<table><tr><th>模型</th><th>用途</th><th>官方来源</th><th>HTTP</th><th>状态</th></tr>
{''.join(w_rows)}
</table>

<h2>7. depth_pose 实测数值（slot 15）</h2>
<table>
<tr><th>项</th><th>值</th></tr>
<tr><td>深度帧数</td><td>{dp.get('num_depth_frames')}（= 输入帧数 {meta.get('derived',{}).get('num_frames')}）</td></tr>
<tr><td>深度分辨率</td><td>{dp.get('depth_shape')}</td></tr>
<tr><td>深度范围（相对尺度）</td><td>{dp.get('depth_min')} – {dp.get('depth_max')}</td></tr>
<tr><td>相机平移总量</td><td>{dp.get('camera_translation_total_m')}（DA3 为相对尺度，绝对值无物理意义）</td></tr>
<tr><td>相机旋转总量</td><td>{dp.get('camera_rotation_total_deg')}°</td></tr>
<tr><td>内参</td><td>{html.escape(json.dumps((dp.get('intrinsics') or {}).get('left', {}), ensure_ascii=False))}</td></tr>
</table>

<h2>8. 尺度问题提前量化：metric vs relative DA3</h2>
<table>
<tr><th>checkpoint</th><th>深度中位数</th><th>p2 – p98</th><th>is_metric 标志</th><th>focal</th><th>hfov</th></tr>
{metric_rows}
</table>
<p class="sub">
 metric 变体的数值量级明显更接近"米"（8 帧中位数稳定 2.3–2.9，无跨帧漂移），但它<b>不返回内参/位姿</b>（focal/hfov 为 null），
 所以不能单独替换 <code>depth_pose</code>；现实做法是 <code>DA3-LARGE</code> 出位姿 + <code>DA3METRIC-LARGE</code> 出米制深度。
 两个 checkpoint 的 <code>is_metric</code> 字段都是空 dict，<b>不能靠它判断尺度是否可信</b>。
 另外 LIBERO-Ego 没有米制深度真值，所以"2.57 是米"只是量级合理性，不是精度验证。
</p>

<p class="sub" style="margin-top:26px">
 生成的页面只引用 <code>media/</code> 下的相对路径，整个 <code>report/</code> 目录可直接拷到 Windows 用浏览器打开。
</p>
</main></body></html>
"""
    idx = os.path.join(REPORT, "index.html")
    with open(idx, "w") as f:
        f.write(page)
    total = sum(os.path.getsize(os.path.join(MEDIA, f)) for f in os.listdir(MEDIA))
    print(f"[html] {idx}")
    print(f"[html] {len(copied)} media files, {total/1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

