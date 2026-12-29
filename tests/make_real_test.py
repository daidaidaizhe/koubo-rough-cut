#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用真实真人普通话语音（KeSpeech 片段）构造带已知答案的测试视频。

用法: python outputs/roughcut/tests/make_real_test.py
"""
from __future__ import annotations
import io
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

PARQUET = os.environ.get("KESPEECH_PARQUET", "work/kespeech.parquet")
OUT_WAV = "work/real_talk.wav"
OUT_MP4 = "work/real_talk.mp4"
OUT_GT = "work/real_truth.json"
SR = 16000


def load_clips(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path).to_pydict()
    clips = []
    for i in range(t["audio"].__len__()):
        a = t["audio"][i]
        b = a["bytes"] if isinstance(a, dict) else a
        x, sr = sf.read(io.BytesIO(b))
        clips.append({"speaker": t["speaker"][i], "text": t["chinese_text"][i],
                      "x": np.asarray(x, dtype=np.float32), "sr": sr})
    return clips


def resample(x, sr, target=SR):
    if sr == target:
        return x
    n = int(len(x) * target / sr)
    t = np.linspace(0, len(x) - 1, n)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


def trim_silence(a, pad=0.02):
    """去掉片段头尾静音，让片段边界 = 说话边界。"""
    hop = 160
    n = len(a) // hop
    if n == 0:
        return a
    rms = np.array([float(np.sqrt(np.mean(a[i*hop:(i+1)*hop] ** 2))) for i in range(n)])
    thr = max(0.004, 0.12 * float(np.max(rms)))
    idx = [i for i, v in enumerate(rms) if v >= thr]
    if not idx:
        return a
    s = max(0, idx[0] * hop - int(pad * SR))
    e = min(len(a), (idx[-1] + 1) * hop + int(pad * SR))
    return a[s:e]


def noise_burst(n, rng):
    """咳嗽/杂音样的短促噪声：噪声 + 包络。"""
    x = rng.standard_normal(n).astype(np.float32)
    env = np.hanning(n)
    return (x * env * 0.18).astype(np.float32)


def main():
    clips = load_clips(PARQUET)
    by_sp = {}
    for c in clips:
        by_sp.setdefault(c["speaker"], []).append(c)
    sp = max(by_sp, key=lambda s: sum(len(x["x"]) for x in by_sp[s]))
    pool = sorted(by_sp[sp], key=lambda c: len(c["x"]))
    for c in pool:
        c["x"] = trim_silence(c["x"])
    print("speaker %s clips %d total %.1fs" % (sp, len(pool), sum(len(c['x'])/SR for c in pool)))

    rng = np.random.default_rng(7)
    seq = []          # (kind, bad, audio, text)
    idx = 0

    def take(n):
        c = pool[idx % len(pool)]
        idx_local = None
        return c

    # 用不同片段构成一段"口播"
    used = []
    def pick(i):
        return pool[i % len(pool)]

    units = []
    audio = []
    cursor = 0.0

    def add(kind, bad, arr, text, targets):
        nonlocal cursor
        a, b = cursor, cursor + len(arr) / SR
        units.append({"idx": len(units), "kind": kind, "bad": bad, "start": a, "end": b,
                      "text": text, "targets": targets, "target_len": sum(t[1]-t[0] for t in targets)})
        audio.append(arr)
        cursor = b

    sil = lambda d: np.zeros(int(d * SR), dtype=np.float32)

    add("clean", False, pick(0)["x"], pick(0)["text"], [])
    d = 3.5
    add("pause", True, sil(d), "", [[cursor, cursor + d - 0.5]])
    rep = pick(1)
    add("clean", False, rep["x"], rep["text"], [])
    add("gap", False, sil(0.45), "", [])
    add("repeat", True, rep["x"], rep["text"] + "(重复)", [[cursor, cursor + len(rep["x"])/SR]])
    d = 4.0
    add("pause", True, sil(d), "", [[cursor, cursor + d - 0.5]])
    add("clean", False, pick(2)["x"], pick(2)["text"], [])
    add("gap", False, sil(0.35), "", [])
    nb = noise_burst(int(0.34 * SR), rng)
    add("noise", True, nb, "(杂音)", [[cursor, cursor + len(nb)/SR]])
    add("gap", False, sil(0.35), "", [])
    add("clean", False, pick(3)["x"], pick(3)["text"], [])
    d = 1.6
    add("pause", True, sil(d), "", [[cursor, cursor + d - 0.5]])
    add("clean", False, pick(4)["x"], pick(4)["text"], [])
    add("gap", False, sil(0.6), "", [])
    add("clean", False, pick(5)["x"], pick(5)["text"], [])
    add("gap", False, sil(1.1), "", [])
    add("clean", False, pick(6)["x"], pick(6)["text"], [])
    add("tail", True, sil(0.9), "", [[cursor, cursor + 0.9]])

    full = np.concatenate(audio)
    sf.write(OUT_WAV, full, SR)
    total = len(full) / SR
    cmd = ["ffmpeg", "-y", "-hide_banner", "-f", "lavfi", "-i",
           "color=c=0x202020:s=640x360:r=30:d=%.3f" % total, "-i", OUT_WAV,
           "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", "-b:a", "128k",
           "-shortest", OUT_MP4]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("ffmpeg 失败:", r.stderr[-500:])
        return 1
    gt = {"duration": total, "pause_keep": 0.5, "units": units, "source": "KeSpeech 真人普通话"}
    json.dump(gt, open(OUT_GT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("built %s  %.2fs  units=%d bad=%d" % (OUT_MP4, total, len(units),
          sum(1 for u in units if u["bad"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
