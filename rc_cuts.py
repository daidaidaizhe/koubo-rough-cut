#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把候选剪辑点吸附到静音边界，合并相邻区间，算出保留片段。"""
from __future__ import annotations

SILENCE_EXTEND = 0.30
MERGE_GAP = 0.12
MIN_KEEP = 0.20


def _block_index(blocks, t):
    for i, (kind, a, b) in enumerate(blocks):
        if a <= t <= b:
            return i
    return -1


def _speech_block(blocks, t):
    """包含时间 t 的说话段索引（优先说话段，避免被相邻静音段吞掉）。"""
    for i, (kind, a, b) in enumerate(blocks):
        if kind == "speech" and a - 0.05 <= t <= b + 0.05:
            return i
    return -1


def refine_cut(c, blocks):
    """把剪点吸附到相邻的短静音段，避免剪在词中间；不跨过长静音。"""
    if isinstance(c, dict):
        s, e, kind = float(c["start"]), float(c["end"]), c["kind"]
    else:
        s, e, kind = float(c.start), float(c.end), c.kind
    if kind == "silence":
        return max(0.0, s), min(1e9, e)
    i = _speech_block(blocks, s)
    if i >= 0:
        s = max(s, blocks[i][1])
        if i > 0 and blocks[i - 1][0] == "silence":
            gap, dur = s - blocks[i - 1][2], blocks[i - 1][2] - blocks[i - 1][1]
            if gap <= 0.15 and dur <= SILENCE_EXTEND:
                s = blocks[i - 1][1]
    j = _speech_block(blocks, e)
    if j >= 0:
        e = min(e, blocks[j][2])
        if j + 1 < len(blocks) and blocks[j + 1][0] == "silence":
            gap, dur = blocks[j + 1][1] - e, blocks[j + 1][2] - blocks[j + 1][1]
            if gap <= 0.15 and dur <= SILENCE_EXTEND:
                e = blocks[j + 1][2]
    if e <= s:
        return None
    return s, e


def merge_cuts(cuts, merge_gap=MERGE_GAP):
    cuts = sorted(cuts, key=lambda c: (c.start, c.end))
    merged = []
    for c in cuts:
        # 只合并同一置信档的相邻区间：高置信的剪辑不能把"建议剪"的区间
        # 一起带走，否则相邻的干净内容会被误剪。
        if merged and c.start <= merged[-1]["end"] + merge_gap and c.tier == merged[-1]["tier"]:
            m = merged[-1]
            m["end"] = max(m["end"], c.end)
            m["confidence"] = max(m["confidence"], c.confidence)
            m["reasons"].append(c.reason)
            m["kinds"].append(c.kind)
            if not m["text"]:
                m["text"] = c.text
            m["tier"] = "auto" if (m["tier"] == "auto" or c.tier == "auto") else m["tier"]
            m["selected"] = m["selected"] or (c.tier == "auto")
            m["ids"].append(c.cid)
        else:
            merged.append({
                "start": c.start, "end": c.end, "kind": c.kind, "kinds": [c.kind],
                "reason": c.reason, "reasons": [c.reason], "text": c.text,
                "confidence": c.confidence, "tier": c.tier, "ids": [c.cid],
                "selected": c.tier == "auto",
            })
    for i, m in enumerate(merged):
        m["cid"] = i
    return merged


def kept_segments(merged, total, min_keep=MIN_KEEP, blocks=None):
    """返回 (选中的剪辑段, 保留的时间区间列表)。太短的保留段会被并入相邻剪辑。"""
    sel = sorted([m for m in merged if m["selected"]], key=lambda m: m["start"])
    changed = True
    while changed:
        changed = False
        for i in range(1, len(sel)):
            if sel[i]["start"] - sel[i - 1]["end"] < min_keep:
                sel[i - 1]["end"] = sel[i]["end"]
                sel[i - 1]["kinds"] = sel[i - 1]["kinds"] + sel[i]["kinds"]
                sel[i - 1]["reasons"] = sel[i - 1]["reasons"] + sel[i]["reasons"]
                if not sel[i - 1]["text"]:
                    sel[i - 1]["text"] = sel[i]["text"]
                sel.pop(i)
                changed = True
                break
    kept = []
    cur = 0.0
    for m in sel:
        if m["start"] - cur > 0.01:
            kept.append((cur, m["start"]))
        cur = max(cur, m["end"])
    if total - cur > 0.01:
        kept.append((cur, total))
    return sel, kept
