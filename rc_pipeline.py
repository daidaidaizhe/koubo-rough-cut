#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""主流程：音频 -> 时间轴 -> 词对齐 -> 规则 -> 剪辑区间。"""
from __future__ import annotations

import json
import os

import numpy as np

from rc_audio import extract_audio, load_envelope, texture_stats
from rc_cuts import kept_segments, merge_cuts, refine_cut
from rc_envelope import detect_envelope_repeats
from rc_rules import Config, detect_all, island_fit
from rc_timeline import (align_words, anchor_words, block_boundaries, build_timeline,
                      merge_speech, snap_boundary)


def get_words(wav, model_name="large-v3", device="auto", cache=None, vad=True):
    """ASR，可选缓存。返回 (词列表, 句子段列表)。"""
    if cache and os.path.exists(cache):
        d = json.load(open(cache, encoding="utf-8"))
        words = [{"text": w["t"], "norm": w["n"], "s": w["s"], "e": w["e"], "sid": w.get("sid", -1)}
                 for w in d["words"]]
        return words, d.get("segs", [])
    from rc_asr import ASR
    from rc_models import ensure_model
    model = ensure_model(model_name, quiet=True)
    asr = ASR(model_name=model, language="zh", device=device, vad=vad)
    words, segs = asr.transcribe(wav)
    if cache:
        json.dump({"words": [{"t": w["text"], "n": w["norm"], "s": w["s"], "e": w["e"], "sid": w["sid"]}
                             for w in words],
                   "segs": segs},
                  open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return words, segs


def drop_hallucinated(words, env, hop_ms, level, ratio):
    """Whisper 在静音里会产生幻觉词（中文常见如"说错了""谢谢"）。

    判据：词覆盖的区间平均能量低于说话电平的 ratio（默认 22%）→ 不可信。
    """
    if not words or level <= 0 or len(env) == 0:
        return words, []
    step = hop_ms / 1000.0
    out, dropped = [], []
    for w in words:
        i0 = max(0, int(w["s"] / step))
        i1 = min(len(env), int(w["e"] / step) + 1)
        if i1 <= i0:
            i0 = max(0, min(len(env) - 1, int(w["s"] / step)))
            i1 = i0 + 1
        if float(np.mean(env[i0:i1])) < level * ratio:
            dropped.append(w)
        else:
            out.append(w)
    return out, dropped


def build_units(islands, assigned, boundaries):
    """把说话岛按 ASR 句子段切成"句单元"，用于整句重复 / 重起句检测。

    说话岛可能被短静音合并成一大块，直接用岛边界会吃掉相邻的干净句子；
    句子段边界更细，剪辑更准。
    """
    units = []
    off = 0
    for idx, ws in enumerate(assigned):
        if not ws:
            off += 0
            continue
        a, b = islands[idx][1], islands[idx][2]
        i = 0
        while i < len(ws):
            sid = ws[i].get("sid", -1)
            j = i
            while j < len(ws) and ws[j].get("sid", -1) == sid:
                j += 1
            grp = ws[i:j]
            s0 = max(a, min(w["s"] for w in grp))
            e0 = min(b, max(w["e"] for w in grp))
            s0 = snap_boundary(s0, boundaries)
            e0 = snap_boundary(e0, boundaries)
            if e0 <= s0:
                e0 = min(b, max(w["e"] for w in grp))
            if e0 - s0 >= 0.12:
                units.append({"isl": idx, "start": s0, "end": e0,
                              "text": "".join(w["norm"] for w in grp),
                              "raw": "".join(w["text"] for w in grp),
                              "i0": off + i, "i1": off + j - 1})
            i = j
        off += len(ws)
    units.sort(key=lambda u: (u["start"], u["end"]))
    return units


def analyze(video, cfg=None, model_name="large-v3", device="auto", workdir="work",
            use_cache=None):
    cfg = cfg or Config()
    wav = os.path.join(workdir, "audio_16k.wav")
    extract_audio(video, wav)
    env, hop, total = load_envelope(wav)
    blocks, floor, level, thr = build_timeline(env, hop, total)
    islands = [b for b in merge_speech(blocks, max_gap=0.25) if b[0] == "speech"]
    words, segs = get_words(wav, model_name, device, use_cache, vad=cfg.vad)
    words, dropped = drop_hallucinated(words, env, hop, level, cfg.halluc_ratio)
    assigned = align_words(islands, words)
    anchor_words(islands, assigned)
    fits = island_fit(islands, assigned)
    units = build_units(islands, assigned, block_boundaries(blocks))
    tokens = [w for ws in assigned for w in ws]
    flat, zcr = texture_stats(wav, hop)
    cuts = detect_all(islands, assigned, fits, tokens, blocks, total, cfg,
                      env=env, hop_ms=hop, flat=flat, zcr=zcr, level=level, units=units)
    if cfg.envelope_repeat:
        cuts += detect_envelope_repeats(islands, env, hop, assigned, cfg)
    for i, c in enumerate(cuts):
        c.cid = i
    # 词级剪辑的边界吸附到句子边界：Whisper 的词时间戳有零点几秒的漂移，
    # 直接剪在句子中间会吃掉相邻的干净内容。
    ubounds = sorted({u["start"] for u in units} | {u["end"] for u in units})
    for c in cuts:
        if c.kind in ("repeat", "self_correct", "restart", "filler"):
            ns = snap_boundary(c.start, ubounds, cfg.snap_max_shift)
            ne = snap_boundary(c.end, ubounds, cfg.snap_max_shift)
            if ns < c.end and ne > c.start:
                c.start, c.end = ns, ne
    refined = []
    for c in cuts:
        r = refine_cut(c, blocks)
        if r is None:
            continue
        c.start, c.end = r
        refined.append(c)
    merged = merge_cuts(refined)
    sel, kept = kept_segments(merged, total, blocks=blocks)
    return {"wav": wav, "env": env, "hop": hop, "total": total, "blocks": blocks,
            "islands": islands, "assigned": assigned, "fits": fits, "tokens": tokens,
            "units": units, "dropped": dropped, "segments": segs,
            "cuts": merged, "selected": sel, "kept": kept, "floor": floor, "level": level,
            "thr": thr, "flat": flat, "zcr": zcr}
