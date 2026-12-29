#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""口播视频自动粗剪（中文普通话）。

用法:
    python roughcut.py 视频.mp4
    python roughcut.py 视频.mp4 -o 成片.mp4
    python roughcut.py 视频.mp4 --review          # 浏览器逐条确认后再渲染
    python roughcut.py 视频.mp4 --mode report     # 只输出剪辑清单，不渲染
    python roughcut.py 视频.mp4 --fillers loose   # 更激进地删口癖
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from rc_cuts import kept_segments
from rc_pipeline import analyze
from rc_render import duration, has_audio, render
from rc_rules import Config


def ts(t):
    return "%02d:%05.2f" % (int(t // 60), t % 60)


def line(m, flag):
    kinds = "/".join(sorted(set(m["kinds"])))
    return "  [%s] %s -> %s  %-12s conf=%.2f  %s" % (
        flag, ts(m["start"]), ts(m["end"]), kinds, m["confidence"],
        "; ".join(m["reasons"]))


def print_report(plan):
    total = plan["total"]
    print("=" * 78)
    print("说话岛（时间轴由音量包络确定，共 %d 段）" % len(plan["islands"]))
    for i, (kind, a, b) in enumerate(plan["islands"]):
        txt = "".join(w["text"] for w in plan["assigned"][i]) or "(无识别文字)"
        print("  %2d  %s - %s  %s" % (i, ts(a), ts(b), txt))
    print("-" * 78)
    print("自动剪辑点")
    removed = 0.0
    for m in plan["selected"]:
        removed += m["end"] - m["start"]
        print(line(m, "剪"))
    if plan["suggestions"]:
        print("建议剪辑点（默认不剪，可用 --mode all 或 --review 确认）")
        for m in plan["suggestions"]:
            print(line(m, "."))
    print("-" * 78)
    print("原时长 %.1fs | 自动剪掉 %.1fs (%.1f%%) | 成片约 %.1fs"
          % (total, removed, 100.0 * removed / max(total, 1), total - removed))
    if removed / max(total, 1) > 0.45:
        print("提示：剪掉了超过 45%%，建议 --review 人工确认。")


def save_lists(workdir, video, plan):
    tp = os.path.join(workdir, "transcript.txt")
    with open(tp, "w", encoding="utf-8") as f:
        for i, (kind, a, b) in enumerate(plan["islands"]):
            txt = "".join(w["text"] for w in plan["assigned"][i])
            f.write("[%s - %s] %s" % (ts(a), ts(b), txt))
            f.write(chr(10))
    ep = os.path.join(workdir, "edits.json")
    with open(ep, "w", encoding="utf-8") as f:
        json.dump({"video": video, "duration": plan["total"], "cuts": plan["cuts"]},
                  f, ensure_ascii=False, indent=2)
    return ep, tp


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        # 没有参数：打开图形界面（双击 exe 走这里）
        from gui import main as gui_main
        return gui_main([])
    ap = argparse.ArgumentParser(description="口播视频自动粗剪（中文普通话）")
    ap.add_argument("video", help="输入视频 (mp4/mov/mkv)")
    ap.add_argument("-o", "--output", help="输出 mp4，默认 <视频名>_粗剪.mp4")
    ap.add_argument("--model", default="large-v3",
                    help="whisper 模型: large-v3 / large-v3-turbo / medium / small")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--language", default="zh")
    ap.add_argument("--mode", choices=["auto", "all", "report"], default="auto",
                    help="auto=只剪高置信项; all=把建议项也剪; report=只出清单")
    ap.add_argument("--pause-threshold", type=float, default=1.2,
                    help="停顿超过几秒才剪 (默认 1.2)")
    ap.add_argument("--pause-keep", type=float, default=0.5,
                    help="剪停顿后保留几秒 (默认 0.5)")
    ap.add_argument("--fillers", choices=["strict", "loose", "off"], default="strict",
                    help="strict=只删明显口癖; loose=也删啊/那个/这个; off=不删")
    ap.add_argument("--noise", choices=["on", "off"], default="on",
                    help="是否检测说话中间的杂音（咳嗽、蜂鸣、静电噪声）")
    ap.add_argument("--no-envelope", action="store_true",
                    help="不做包络重复检测（只靠文字重复）")
    ap.add_argument("--pause-min", type=float, default=0.25,
                    help="开头/结尾静音小于多少秒不剪 (默认 0.25)")
    ap.add_argument("--review", action="store_true", help="打开浏览器审阅界面")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--work", help="工作目录 (存 wav / 清单 / 日志)")
    ap.add_argument("--cache", help="ASR 结果缓存 json（同一个视频重跑更快）")
    args = ap.parse_args(argv)

    video = os.path.abspath(args.video)
    if not os.path.exists(video):
        print("找不到视频:", video)
        return 1
    base = os.path.splitext(video)[0]
    out = args.output or (base + "_粗剪.mp4")
    workdir = args.work or (base + "_粗剪_work")
    os.makedirs(workdir, exist_ok=True)

    cfg = Config(pause_threshold=args.pause_threshold, pause_keep=args.pause_keep,
                 filler_mode=args.fillers, noise_mode=args.noise,
                 envelope_repeat=not args.no_envelope,
                 min_edge_silence=args.pause_min)
    print("分析 " + os.path.basename(video) + " ...")
    t0 = time.time()
    plan = analyze(video, cfg, args.model, args.device, workdir, args.cache)
    plan["suggestions"] = [m for m in plan["cuts"] if not m["selected"]]
    print("分析耗时 %.1fs | %d 个说话岛 | %d 个剪辑点（自动 %d，建议 %d）"
          % (time.time() - t0, len(plan["islands"]), len(plan["cuts"]),
             len(plan["selected"]), len(plan["suggestions"])))
    print_report(plan)
    ep, tp = save_lists(workdir, video, plan)
    print("剪辑清单: " + ep)
    print("逐岛字幕: " + tp)

    if args.mode == "report":
        print("report 模式：不渲染。去掉 --mode report 或用 --review 生成成片。")
        return 0

    if args.mode == "all":
        for m in plan["cuts"]:
            m["selected"] = True
        plan["selected"], plan["kept"] = kept_segments(plan["cuts"], plan["total"],
                                                      blocks=plan["blocks"])
        plan["suggestions"] = []

    if args.review:
        from rc_review import serve
        print("审阅界面: http://127.0.0.1:%d" % args.port)
        serve(video, plan["cuts"], out, plan["total"], workdir, args.port)
        return 0

    audio = has_audio(video)
    t0 = time.time()
    print("渲染中 ... 保留 %d 段" % len(plan["kept"]))
    render(video, plan["kept"], out, total=plan["total"], audio=audio,
           log_path=os.path.join(workdir, "render.log"))
    print("完成: %s  时长 %.1fs  (渲染 %.1fs)" % (out, duration(out), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
