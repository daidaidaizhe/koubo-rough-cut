#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""粗剪规则：在说话岛 + 词的时间轴上找出要剪掉的片段。

tier = auto 高置信，默认剪；suggest 中等置信，默认不剪，可在复核界面勾选。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from rc_audio import moving_mean

HARD_FILLERS = {"嗯", "呃", "额", "唔", "emm", "em", "uh", "uhh", "嘿嘿", "咳咳", "嗯嗯", "呃呃", "哈"}
SOFT_FILLERS = {"啊", "哦", "哎", "唉", "那个", "这个", "就是", "其实", "那么", "的话", "然后"}
CORRECT_MARKERS = {"不对", "说错了", "搞错了", "错了", "应该是", "应该", "更正", "纠正",
                   "说错", "写错", "重新", "再来", "不不", "不是", "其实不是"}
SENTENCE_END = re.compile(r"[。！？；]")


@dataclass
class Config:
    pause_threshold: float = 1.2
    pause_keep: float = 0.5
    max_repeat_len: int = 14
    max_repeat_gap: float = 3.0
    max_repeat_gap_tokens: int = 6
    snap_max_shift: float = 0.45
    filler_mode: str = "strict"
    unnamed_island_max: float = 1.2
    restart_min_chars: int = 6
    restart_max_gap: float = 3.0
    correct_max_tokens: int = 12
    noise_flat: float = 0.70
    noise_zcr: float = 0.18
    noise_min_dur: float = 0.25
    noise_max_dur: float = 3.0
    tone_min_dur: float = 0.35
    tone_std: float = 0.06
    noise_smooth: float = 0.10
    noise_mode: str = "on"
    envelope_repeat: bool = True
    vad: bool = False
    halluc_ratio: float = 0.22
    min_edge_silence: float = 0.25


@dataclass
class Cut:
    start: float
    end: float
    kind: str
    reason: str
    text: str
    confidence: float
    tier: str
    i0: int = -1
    i1: int = -1
    cid: int = 0


def sim(a, b):
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 1.0 - prev[len(b)] / max(len(a), len(b))


def island_fit(islands, assigned):
    """每个岛的词有多少真实落在岛内（1 = 完全落在岛内）。"""
    fits = []
    for idx, ws in enumerate(assigned):
        a, b = islands[idx][1], islands[idx][2]
        if not ws or b <= a:
            fits.append(0.0)
            continue
        s0 = min(w.get("raw_s", w["s"]) for w in ws)
        e0 = max(w.get("raw_e", w["e"]) for w in ws)
        ov = max(0.0, min(e0, b) - max(s0, a))
        fits.append(ov / (b - a))
    return fits


def detect_pause(blocks, total, cfg):
    cuts = []
    for kind, a, b in blocks:
        if kind != "silence":
            continue
        dur = b - a
        if a <= 0.5 or b >= total - 0.5:
            if dur > cfg.min_edge_silence:
                cuts.append(Cut(a, b, "silence", "开头/结尾静音 %.1fs" % dur, "", 0.95, "auto"))
        elif dur >= cfg.pause_threshold:
            keep = min(cfg.pause_keep, dur)
            cuts.append(Cut(a, b - keep, "silence",
                            "停顿 %.1fs（保留 %.1fs）" % (dur, keep), "", 0.90, "auto"))
    return cuts


def detect_unnamed_islands(islands, assigned, fits, cfg, env=None, flat=None,
                           zcr=None, hop_ms=10):
    """岛内没有任何识别到的词：通常是嗯/呃/咳嗽/按键这类短杂音。

    但 Whisper 有时把一段正常说话完全漏识别，直接剪会吃掉干净内容。
    所以先看纹理：噪声样（谱平坦 / 过零率高）才自动剪；语音样的只建议剪。
    """
    cuts = []
    step = hop_ms / 1000.0
    for idx, (kind, a, b) in enumerate(islands):
        dur = b - a
        if dur < 0.10 or fits[idx] > 0.05:
            continue
        speech_like = False
        if env is not None and flat is not None and zcr is not None:
            i0 = max(0, int(a / step))
            i1 = min(len(flat), int(b / step))
            if i1 > i0:
                fm = float(np.mean(flat[i0:i1]))
                zm = float(np.mean(zcr[i0:i1]))
                speech_like = fm < cfg.noise_flat * 0.7 and zm < cfg.noise_zcr * 0.7
        if speech_like:
            cuts.append(Cut(a, b, "noise", "未识别的说话段 %.2fs（包络像语音，需人工确认）" % dur,
                            "", 0.50, "suggest", idx, idx))
        else:
            tier = "auto" if dur <= cfg.unnamed_island_max else "suggest"
            cuts.append(Cut(a, b, "noise", "短促杂音 %.2fs（没有识别到的词）" % dur, "",
                            0.85 if tier == "auto" else 0.55, tier, idx, idx))
    return cuts


def detect_filler_islands(islands, assigned, cfg):
    """整个岛就是口癖（孤立的"那个"、"嗯嗯"）→ 剪整段。"""
    cuts = []
    for idx, (kind, a, b) in enumerate(islands):
        ws = assigned[idx]
        if not ws:
            continue
        if all(w["norm"] in HARD_FILLERS or w["norm"] in SOFT_FILLERS for w in ws):
            hard = all(w["norm"] in HARD_FILLERS for w in ws)
            txt = "".join(w["text"] for w in ws)
            cuts.append(Cut(a, b, "filler", "整段口癖「%s」" % txt, txt,
                            0.85 if hard else 0.72, "auto", idx, idx))
    return cuts


def detect_fillers(tokens, cfg):
    cuts = []
    for i, w in enumerate(tokens):
        t = w["norm"]
        if t in HARD_FILLERS:
            conf, tier = 0.92, "auto"
        elif cfg.filler_mode == "loose" and t in SOFT_FILLERS:
            conf, tier = 0.55, "suggest"
        else:
            continue
        cuts.append(Cut(w["s"], w["e"], "filler", "口癖「%s」" % t, t, conf, tier, i, i))
    return cuts


def whole_island(i0, i1, tokens):
    """token 区间 [i0, i1] 是否正好是某个说话岛的全部内容。"""
    if i0 < 0 or i1 >= len(tokens):
        return False
    idx = tokens[i0].get("island")
    if idx is None or idx < 0:
        return False
    return all(t.get("island") == idx for t in tokens[i0:i1 + 1]) and         sum(1 for t in tokens if t.get("island") == idx) == i1 - i0 + 1


def detect_repeats(tokens, cfg):
    """词/短语重复：保留第一遍，剪掉第二遍。

    相邻重复（"这个这个"）和短间隔重复（"下跌趋势已经形成下跌趋势"）都能找。
    如果两处重复各自正好是完整的说话岛（整句重复），交给
    detect_sentence_repeats 处理，避免两处都被剪掉。
    """
    cuts = []
    n = len(tokens)
    i = 0
    while i < n:
        found = False
        for L in range(min(cfg.max_repeat_len, n - i), 1, -1):
            a = "".join(tokens[k]["norm"] for k in range(i, i + L))
            if len(a) < 2:
                continue
            max_gap = cfg.max_repeat_gap_tokens if len(a) >= 4 else 0
            for gap in range(0, max_gap + 1):
                j = i + L + gap
                if j + L > n:
                    break
                b = "".join(tokens[k]["norm"] for k in range(j, j + L))
                if not (a == b or (len(a) >= 3 and sim(a, b) >= 0.85)):
                    continue
                tgap = tokens[j]["s"] - tokens[i + L - 1]["e"]
                if tgap > cfg.max_repeat_gap:
                    continue
                both_full = whole_island(i, i + L - 1, tokens) and whole_island(j, j + L - 1, tokens)
                if both_full and tokens[i].get("island") != tokens[j].get("island"):
                    i = i + L
                    found = True
                    break
                conf = 0.95 if a == b else 0.82
                if gap == 0:
                    tier = "auto" if L >= 2 or tgap <= 0.8 else "suggest"
                else:
                    tier = "auto" if len(a) >= 4 and gap <= 3 else "suggest"
                cuts.append(Cut(tokens[j]["s"], tokens[j + L - 1]["e"], "repeat",
                                "重复「%s」（间隔 %.2fs）" % (b, tgap), b, conf, tier, j, j + L - 1))
                i = j + L
                found = True
                break
            if found:
                break
        if not found:
            i += 1
    return cuts

def detect_sentence_repeats(units, cfg):
    """相邻两句是同一句话（整句重复）→ 剪掉后一句。"""
    cuts = []
    for i in range(len(units) - 1):
        u, v = units[i], units[i + 1]
        a, b = u["text"], v["text"]
        if len(a) < 3 or len(b) < 3:
            continue
        gap = max(0.0, v["start"] - u["end"])
        if gap > cfg.max_repeat_gap:
            continue
        if a == b or (sim(a, b) >= 0.80):
            tier = "auto" if gap <= 0.8 else "suggest"
            cuts.append(Cut(v["start"], v["end"], "repeat",
                            "整句重复「%s」" % a[:20], a,
                            0.88 if tier == "auto" else 0.60, tier, u["isl"], v["isl"]))
    return cuts

def detect_self_correction(tokens, cfg):
    """改口："……不对/说错了……" → 剪掉从本句开头到改口词。

    改口词可能是单 token（不对），也可能是两个 token（说 + 错了）。
    """
    cuts = []
    n = len(tokens)
    for i, w in enumerate(tokens):
        if w["norm"] in CORRECT_MARKERS:
            j_end = i
            marker = w["norm"]
        elif i + 1 < n and (w["norm"] + tokens[i + 1]["norm"]) in CORRECT_MARKERS:
            j_end = i + 1
            marker = w["norm"] + tokens[i + 1]["norm"]
        else:
            continue
        isl = w.get("island")
        j = i - 1
        while j >= 0:
            if SENTENCE_END.search(tokens[j]["text"]):
                break
            if i - j > cfg.correct_max_tokens:
                break
            if isl is not None and tokens[j].get("island") != isl:
                break
            j -= 1
        j = max(j + 1, i - cfg.correct_max_tokens)
        if i - j < 2:
            continue
        text = "".join(tokens[k]["text"] for k in range(j, j_end + 1))
        cuts.append(Cut(tokens[j]["s"], tokens[j_end]["e"], "self_correct",
                        "改口「%s」" % text, text, 0.80, "auto", j, j_end))
    out = []
    for c in cuts:
        if any(o.start <= c.start and c.end <= o.end for o in out):
            continue
        out.append(c)
    return out

def detect_restarts(units, cfg):
    """重起句：前一句是后一句的开头（说到一半重来）→ 剪掉前一句。"""
    cuts = []
    for i in range(len(units) - 1):
        u, v = units[i], units[i + 1]
        a_txt, b_txt = u["text"], v["text"]
        if len(a_txt) < cfg.restart_min_chars or len(b_txt) < cfg.restart_min_chars:
            continue
        if max(0.0, v["start"] - u["end"]) > cfg.restart_max_gap:
            continue
        k = 0
        while k < min(len(a_txt), len(b_txt)) and a_txt[k] == b_txt[k]:
            k += 1
        if k < cfg.restart_min_chars or a_txt == b_txt or k >= len(a_txt) - 1:
            continue
        conf = 0.80 if k >= 0.6 * len(a_txt) else 0.62
        cuts.append(Cut(u["start"], u["end"], "restart",
                        "重起句「%s」→「%s」" % (a_txt[:18], b_txt[:18]), a_txt,
                        conf, "auto", u["isl"], u["isl"]))
    return cuts

def detect_texture_noise(islands, env, hop_ms, flat, zcr, level, cfg):
    """说话中间的"不和谐声音"：咳嗽、静电噪声、蜂鸣、外放音乐等。

    判断依据（在说话岛内部）：
      - 噪声样：谱平坦度高（接近白噪声）
      - 纯音样：过零率高且谱平坦度中等，且过零率稳定（蜂鸣/提示音）
    """
    cuts = []
    if cfg.noise_mode == "off" or not islands or len(flat) == 0:
        return cuts
    step = hop_ms / 1000.0
    k = max(2, int(cfg.noise_smooth / step))
    fs = moving_mean(flat, k)
    zs = moving_mean(zcr, k)
    n = len(fs)
    max_ext = int(0.15 / step)

    def is_hot(i):
        if i < 0 or i >= n or i >= len(env):
            return False, ""
        if env[i] < level * 0.30:
            return False, ""
        if fs[i] >= cfg.noise_flat:
            return True, "flat"
        if zs[i] >= cfg.noise_zcr and fs[i] >= 0.30:
            return True, "tone"
        return False, ""

    def may_extend(i):
        if i < 0 or i >= n or i >= len(env):
            return False
        return env[i] >= level * 0.08 and (flat[i] >= cfg.noise_flat * 0.6 or zcr[i] >= cfg.noise_zcr * 0.7)

    for idx, (kind, a, b) in enumerate(islands):
        i0 = max(0, int(a / step))
        i1 = min(n, int(b / step))
        if i1 - i0 < 3:
            continue
        run = None
        for i in range(i0, i1 + 1):
            hot, why = is_hot(i)
            if hot:
                if run is None:
                    run = [i, i + 1, why]
                else:
                    run[1] = i + 1
                    if why == "flat":
                        run[2] = "flat"
            elif run is not None:
                s, e = run[0], run[1]
                lim = run[0] - max_ext
                while s > lim and s > i0 and may_extend(s - 1):
                    s -= 1
                lim2 = run[1] + max_ext
                while e < lim2 and e < i1 and may_extend(e):
                    e += 1
                start, end = s * step, min(e * step, b)
                dur = end - start
                if cfg.noise_min_dur <= dur <= cfg.noise_max_dur:
                    if run[2] == "flat":
                        conf, tier, label = 0.85, "auto", "杂音（噪声样）"
                    else:
                        z = zcr[run[0]:run[1]]
                        if float(np.std(z)) <= cfg.tone_std and float(np.mean(z)) >= 0.18:
                            conf, tier, label = 0.82, "auto", "杂音（蜂鸣/纯音）"
                        else:
                            conf, tier, label = 0.55, "suggest", "疑似杂音（音段异常）"
                    cuts.append(Cut(start, end, "noise", "%s %.2fs" % (label, dur), "",
                                    conf, tier, idx, idx))
                run = None
    return cuts

def detect_all(islands, assigned, fits, tokens, blocks, total, cfg, env=None, hop_ms=10,
               flat=None, zcr=None, level=0.0, units=None):
    if units is None:
        units = [{"isl": i, "start": isl[1], "end": isl[2],
                  "text": "".join(w["norm"] for w in assigned[i])}
                 for i, isl in enumerate(islands) if assigned[i]]
    cuts = []
    cuts += detect_pause(blocks, total, cfg)
    cuts += detect_unnamed_islands(islands, assigned, fits, cfg, env=env, flat=flat,
                                   zcr=zcr, hop_ms=hop_ms)
    cuts += detect_filler_islands(islands, assigned, cfg)
    cuts += detect_fillers(tokens, cfg)
    cuts += detect_repeats(tokens, cfg)
    cuts += detect_sentence_repeats(units, cfg)
    cuts += detect_self_correction(tokens, cfg)
    cuts += detect_restarts(units, cfg)
    if env is not None and flat is not None:
        cuts += detect_texture_noise(islands, env, hop_ms, flat, zcr, level, cfg)
    for idx, c in enumerate(cuts):
        c.cid = idx
    return cuts
