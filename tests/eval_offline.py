#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""离线评估：用缓存的 ASR 结果快速迭代规则，并统计召回/误剪。

用法:
  python tests/eval_offline.py --video work/real2_talk.mp4 --gt work/real2_truth.json --cache work/real2/real2_words.json --work work/real2
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rc_rules import Config
from rc_pipeline import analyze


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def speech_length(u0, u1, blocks):
    t = 0.0
    for kind, a, b in blocks:
        if kind == "speech":
            t += max(0.0, min(b, u1) - max(a, u0))
    return t


def cut_speech_length(u0, u1, sel, blocks):
    t = 0.0
    for m in sel:
        for kind, a, b in blocks:
            if kind == "speech":
                t += max(0.0, min(b, m["end"], u1) - max(a, m["start"], u0))
    return t


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="work/test_talk.mp4")
    ap.add_argument("--gt", default="work/ground_truth.json")
    ap.add_argument("--mode", default="auto", choices=["auto", "all"])
    ap.add_argument("--fillers", default="strict", choices=["strict", "loose", "off"])
    ap.add_argument("--noise", default="on", choices=["on", "off"])
    ap.add_argument("--pause-threshold", type=float, default=1.2)
    ap.add_argument("--pause-keep", type=float, default=0.5)
    ap.add_argument("--report", default="work/eval_offline.txt")
    ap.add_argument("--work", default="work")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--dump", action="store_true", help="打印说话岛与对齐后的文字")
    a = ap.parse_args()
    cfg = Config(pause_threshold=a.pause_threshold, pause_keep=a.pause_keep,
                 filler_mode=a.fillers, noise_mode=a.noise)
    res = analyze(a.video, cfg, use_cache=a.cache, workdir=a.work)
    gt = json.load(open(a.gt, encoding="utf-8"))
    blocks = res["blocks"]
    sel = res["selected"] if a.mode == "auto" else res["cuts"]
    lines = ["总时长 %.2fs | 说话岛 %d | 候选剪辑 %d | 自动剪 %d | 保留段 %d"
             % (res["total"], len(res["islands"]), len(res["cuts"]),
                len(res["selected"]), len(res["kept"]))]
    if a.dump:
        lines.append("")
        lines.append("--- 说话岛 ---")
        for i, (kind, x, y) in enumerate(res["islands"]):
            txt = "".join(w["norm"] for w in res["assigned"][i])
            lines.append("  %2d %7.2f-%7.2f fit=%.2f %s" % (i, x, y, res["fits"][i], txt))
    lines.append("")
    hit = miss = fp = 0
    for u in gt["units"]:
        if u["bad"]:
            if u["target_len"] <= 0:
                continue
            cov = sum(overlap(t[0], t[1], m["start"], m["end"]) for t in u["targets"] for m in sel)
            frac = cov / u["target_len"]
            if frac >= 0.80:
                hit += 1
                mark = "HIT "
            else:
                miss += 1
                mark = "MISS"
        else:
            if u["kind"] in ("gap", "silence"):
                continue
            content = speech_length(u["start"], u["end"], blocks)
            if content <= 0.05:
                continue
            ov = cut_speech_length(u["start"], u["end"], sel, blocks)
            frac = ov / content
            if frac > 0.10:
                fp += 1
                mark = "FP  "
            else:
                mark = "ok  "
        lines.append("%s %2d %-11s %7.2f-%7.2f cov=%.2f %s" % (mark, u["idx"], u["kind"],
                     u["start"], u["end"], frac, u["text"][:26]))
    bad = sum(1 for u in gt["units"] if u["bad"] and u["target_len"] > 0)
    clean = sum(1 for u in gt["units"] if not u["bad"] and u["kind"] not in ("gap", "silence"))
    lines.append("")
    lines.append("召回 %d/%d (%.1f%%)  漏剪 %d  误剪干净内容 %d (干净片段 %d 个，误剪率 %.1f%%)"
                 % (hit, bad, hit / max(1, bad) * 100, miss, fp, clean, fp / max(1, clean) * 100))
    lines.append("")
    lines.append("--- 剪掉的片段 ---")
    for m in sel:
        lines.append("  %7.2f-%7.2f %-12s conf=%.2f %s" % (m["start"], m["end"], m["kind"],
                     m["confidence"], "; ".join(m["reasons"])))
    lines.append("")
    lines.append("--- 保留的时间段 ---")
    for a0, b0 in res["kept"]:
        lines.append("  %7.2f-%7.2f (%.2fs)" % (a0, b0, b0 - a0))
    txt = chr(10).join(lines)
    print(txt)
    open(a.report, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
