#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""基于能量包络的"重复"检测：同一段话被说了两遍。

Whisper 会把重复的内容合并（它倾向于去重），所以只靠文字会漏；
包络的自相关能直接看出'再说一遍'，不依赖语言。
"""
from __future__ import annotations

import numpy as np

from rc_audio import smooth
from rc_rules import Cut, sim


def _corr(a, b):
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return 0.0 if d < 1e-9 else float(np.sum(a * b) / d)


def detect_envelope_repeats(islands, env, hop_ms, assigned, cfg):
    cuts = []
    step = hop_ms / 1000.0
    se = smooth(np.asarray(env, dtype="float32"), 5)

    def text_of(idx):
        return "".join(w["norm"] for w in assigned[idx]) if idx < len(assigned) else ""

    # 1) 同一个说话岛内部：包络自相关出现高峰值 -> 后半段是重复
    for idx, (kind, a, b) in enumerate(islands):
        e = se[int(a / step):int(b / step)]
        n = len(e)
        if n < 50:
            continue
        best = None
        for L in range(int(0.30 / step), n - int(0.35 / step)):
            c = _corr(e[:n - L], e[L:])
            if c >= 0.86 and (best is None or c > best[1]):
                best = (L, c)
        if best:
            L, c = best
            cut_at = a + L * step
            ws = assigned[idx] if idx < len(assigned) else []
            # 包络峰值位置有零点几秒的误差；吸附到最近的词起点，
            # 否则剪在词中间会吃掉相邻的干净内容
            starts = [w["s"] for w in ws if a + 0.30 <= w["s"] <= b - 0.30]
            if starts:
                near = min(starts, key=lambda x: abs(x - cut_at))
                if abs(near - cut_at) <= 0.30:
                    cut_at = near
            t1 = "".join(w["norm"] for w in ws if w["s"] < cut_at)
            t2 = "".join(w["norm"] for w in ws if w["s"] >= cut_at)
            has_words = bool(ws)
            strong = (len(t1) >= 2 and len(t2) >= 2 and sim(t1, t2) >= 0.55)
            if not has_words and c >= 0.95:
                strong = True
            cuts.append(Cut(cut_at, b, "repeat", "包络重复（相似度 %.2f）" % c,
                            (t2 or t1)[:20], 0.78 if strong else 0.55,
                            "auto" if strong else "suggest", idx, idx))
    # 2) 相邻说话岛：两段包络高度相似 -> 后一段是重复
    for i in range(len(islands) - 1):
        a0, a1 = islands[i][1], islands[i][2]
        b0, b1 = islands[i + 1][1], islands[i + 1][2]
        di, dj = a1 - a0, b1 - b0
        if di < 0.6 or dj < 0.6 or abs(di - dj) > 0.35 * max(di, dj) or b0 - a1 > 4.0:
            continue
        ea = se[int(a0 / step):int(a1 / step)]
        eb = se[int(b0 / step):int(b1 / step)]
        n = min(len(ea), len(eb))
        if n < 30:
            continue
        c = _corr(ea[:n], eb[:n])
        if c >= 0.88:
            ta, tb = text_of(i), text_of(i + 1)
            same_len = abs(di - dj) <= 0.15 * max(di, dj)
            auto = (not ta or not tb or sim(ta, tb) >= 0.6) or (c >= 0.97 and same_len and b0 - a1 <= 1.5)
            tier = "auto" if auto else "suggest"
            cuts.append(Cut(b0, b1, "repeat", "整段重复（包络相似度 %.2f）" % c,
                            (tb or ta)[:20], 0.75 if auto else 0.50, tier, i + 1, i + 1))
    return cuts
