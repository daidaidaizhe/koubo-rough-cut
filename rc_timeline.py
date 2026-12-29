#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把音频拆成"说话岛"和"静音段"，并把 ASR 的词对齐到说话岛。

Whisper 的词时间戳在长静音之后经常提前 0.3-0.8s，直接用它剪辑会吃掉相邻的词。
能量岛（RMS 包络）是精确的，所以剪辑边界以岛为准，ASR 只负责内容判断。
"""
from __future__ import annotations

import numpy as np

from rc_audio import silence_runs, smooth


def speech_level_stats(env):
    """返回 (静音底噪, 说话电平, 静音阈值)"""
    if len(env) == 0:
        return 0.0, 0.0, 0.01
    level = float(np.percentile(env, 90))
    quiet = [float(v) for v in env if v < level * 0.3]
    floor = float(np.median(quiet)) if quiet else 0.0
    thr = max(floor * 4.0, 0.006)
    thr = min(thr, level * 0.25)
    return floor, level, thr


def build_timeline(env, hop_ms, total, min_silence=0.10):
    """覆盖整条时间轴的 [(kind, start, end)]，kind = speech | silence。"""
    floor, level, thr = speech_level_stats(env)
    runs = silence_runs(smooth(env), hop_ms, thr, min_dur=min_silence)
    blocks = []
    cur = 0.0
    for a, b, _ in runs:
        if a > cur + 1e-6:
            blocks.append(("speech", cur, a))
        blocks.append(("silence", a, b))
        cur = b
    if total - cur > 1e-6:
        blocks.append(("speech", cur, total))
    return blocks, floor, level, thr


def merge_speech(blocks, max_gap=0.25):
    """把被短静音分隔的说话岛合并，避免把一个词组切碎。"""
    out = []
    for kind, a, b in blocks:
        if out and out[-1][0] == "speech" and kind == "silence" and (b - a) <= max_gap:
            out[-1] = ("speech", out[-1][1], b)   # 吸收短静音
        elif out and out[-1][0] == "speech" and kind == "speech" and a - out[-1][2] <= max_gap:
            out[-1] = ("speech", out[-1][1], b)   # 继续同一岛
        else:
            out.append((kind, a, b))
    return out


def block_boundaries(blocks):
    """所有 speech/silence 边界时刻，用于把句单元边界吸附到真实能量边界。"""
    bs = set()
    for kind, a, b in blocks:
        bs.add(a)
        bs.add(b)
    return sorted(bs)


def snap_boundary(t, boundaries, max_shift=0.30):
    best, bd = None, max_shift
    for b in boundaries:
        d = abs(b - t)
        if d <= max_shift and d < bd:
            bd, best = d, b
    return best if best is not None else t


def align_words(islands, words):
    """单调 DP 把 ASR 词对齐到说话岛，消除 ASR 的时间漂移。

    代价以"词的时间窗与岛的重叠比例"为主：重叠越多越便宜，完全不重叠的
    组合付出 0.6 + 距离 的重代价。这样短杂音岛不会把相邻句子里的词吞进去
    （Whisper 的词时间戳经常漂移 0.2-0.8s）。
    """
    W, N = len(words), len(islands)
    if W == 0 or N == 0:
        return [[] for _ in islands]
    mids = [(w["s"] + w["e"]) / 2.0 for w in words]

    def cost(i, j):
        a, b = islands[j][1], islands[j][2]
        s, e = words[i]["s"], words[i]["e"]
        dur = max(0.05, e - s)
        ov = max(0.0, min(e, b) - max(s, a))
        if ov >= 0.25 * dur:
            return (dur - ov) / dur * 0.05
        m = mids[i]
        d = 0.0 if a <= m <= b else min(abs(m - a), abs(m - b))
        return 0.6 + d

    INF = float("inf")
    dp = [[INF] * N for _ in range(W)]
    bt = [[-1] * N for _ in range(W)]
    for j in range(N):
        dp[0][j] = cost(0, j)
    for i in range(1, W):
        for j in range(N):
            best, prev = dp[i - 1][j], j
            if j > 0 and dp[i - 1][j - 1] < best:
                best, prev = dp[i - 1][j - 1], j - 1
            if best < INF:
                dp[i][j] = best + cost(i, j)
                bt[i][j] = prev
    j = min(range(N), key=lambda x: dp[W - 1][x])
    path = [j]
    for i in range(W - 1, 0, -1):
        j = bt[i][j]
        path.append(j)
    path.reverse()
    assigned = [[] for _ in islands]
    for i, j in enumerate(path):
        words[i]["island"] = j
        assigned[j].append(words[i])
    return assigned


def anchor_words(islands, assigned):
    """把岛内词的时间映射到岛的真实边界。原始时间保存在 raw_s/raw_e。"""
    for idx, ws in enumerate(assigned):
        if not ws:
            continue
        a, b = islands[idx][1], islands[idx][2]
        s0 = min(w["s"] for w in ws)
        e0 = max(w["e"] for w in ws)
        delta = ((a - s0) + (b - e0)) / 2.0
        ns, ne = s0 + delta, e0 + delta
        span1 = b - a
        if ne - ns > span1 and span1 > 0.05:
            scale = span1 / (ne - ns)
            for w in ws:
                w["raw_s"], w["raw_e"] = w["s"], w["e"]
                w["s"] = ns + (w["s"] - ns) * scale
                w["e"] = ns + (w["e"] - ns) * scale
        else:
            for w in ws:
                w["raw_s"], w["raw_e"] = w["s"], w["e"]
                w["s"] += delta
                w["e"] += delta
        for w in ws:
            w["s"] = max(a, min(b, w["s"]))
            w["e"] = max(a, min(b, w["e"]))
    return assigned
