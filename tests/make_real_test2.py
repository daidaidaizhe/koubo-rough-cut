#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""更大的真人普通话测试：约 2 分钟，带已知答案，用于统计粗剪准确率。

用法: python outputs/roughcut/tests/make_real_test2.py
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
OUT_WAV = "work/real2_talk.wav"
OUT_MP4 = "work/real2_talk.mp4"
OUT_GT = "work/real2_truth.json"
SR = 16000


def resample(x, sr, target=SR):
    if sr == target:
        return x
    n = int(len(x) * target / sr)
    t = np.linspace(0, len(x) - 1, n)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


def trim_silence(a, pad=0.03):
    hop = 160
    n = len(a) // hop
    if n == 0:
        return a
    rms = np.array([float(np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2))) for i in range(n)])
    thr = max(0.004, 0.12 * float(np.max(rms)))
    idx = [i for i, v in enumerate(rms) if v >= thr]
    if not idx:
        return a
    s = max(0, idx[0] * hop - int(pad * SR))
    e = min(len(a), (idx[-1] + 1) * hop + int(pad * SR))
    return a[s:e]


def noise_burst(n, kind, rng):
    n = max(1, int(n))
    if kind == "cough":
        x = rng.standard_normal(n).astype(np.float32)
        env = np.hanning(n) * (1.0 - np.arange(n) / n * 0.4)
        return (x * env * 0.22).astype(np.float32)
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * 1800 * t).astype(np.float32)
    env = np.minimum(1.0, np.minimum(t / 0.05, (n / SR - t) / 0.05))
    return (tone * env * 0.25).astype(np.float32)


def main():
    import pyarrow.parquet as pq
    t = pq.read_table(PARQUET).to_pydict()
    clips = []
    for i in range(len(t["audio"])):
        a = t["audio"][i]
        b = a["bytes"] if isinstance(a, dict) else a
        x, sr = sf.read(io.BytesIO(b))
        c = resample(np.asarray(x, dtype=np.float32), sr)
        clips.append({"speaker": t["speaker"][i], "text": t["chinese_text"][i] or "",
                      "x": trim_silence(c)})
    by_sp = {}
    for c in clips:
        by_sp.setdefault(c["speaker"], []).append(c)
    pool = max(by_sp.values(), key=lambda v: sum(len(c["x"]) for c in v))
    pool = [c for c in pool if len(c["x"]) / SR > 1.2]
    print("pool speaker %s clips %d total %.1fs" % (pool[0]["speaker"], len(pool),
          sum(len(c["x"]) / SR for c in pool)))
    rng = np.random.default_rng(11)
    units = []
    audio = []
    cursor = 0.0
    used = 0

    def add(kind, bad, arr, text, targets):
        nonlocal cursor
        a, b = cursor, cursor + len(arr) / SR
        units.append({"idx": len(units), "kind": kind, "bad": bad, "start": a, "end": b,
                      "text": text, "targets": targets,
                      "target_len": sum(x[1] - x[0] for x in targets)})
        audio.append(arr)
        cursor = b

    sil = lambda d: np.zeros(int(round(d * SR)), dtype=np.float32)
    dur = lambda arr: len(arr) / SR
    gap = lambda d: add("gap", False, sil(d), "", [])

    def clean():
        nonlocal used
        c = pool[used % len(pool)]
        used += 1
        add("clean", False, c["x"], c["text"], [])
        return c

    def pause(d):
        add("pause", True, sil(d), "", [[cursor, cursor + d - 0.5]])

    def noise(d, kind):
        arr = noise_burst(d * SR, kind, rng)
        add("noise", True, arr, "(杂音 %.2fs)" % dur(arr), [[cursor, cursor + dur(arr)]])

    clean()
    pause(4.0)
    c1 = clean()
    add("repeat", True, c1["x"], c1["text"] + " (整句重复)", [[cursor, cursor + dur(c1["x"])]])
    pause(3.2)
    clean()
    noise(0.55, "cough")
    clean()
    gap(0.35)
    c2 = clean()
    frag = c2["x"][:int(0.75 * SR)]
    add("wordrepeat", True, frag, c2["text"][:8] + " (重复片段)", [[cursor, cursor + dur(frag)]])
    clean()
    pause(1.6)
    clean()
    noise(1.1, "cough")
    clean()
    gap(0.5)
    c3 = clean()
    add("repeat", True, c3["x"], c3["text"] + " (整句重复)", [[cursor, cursor + dur(c3["x"])]])
    pause(2.4)
    clean()
    noise(0.35, "beep")
    clean()
    gap(0.6)
    pause(5.0)
    clean()
    gap(0.4)
    clean()
    pause(1.3)
    clean()
    add("tail", True, sil(1.2), "", [[cursor, cursor + 1.2]])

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
    print("built %s %.2fs units=%d bad=%d" % (OUT_MP4, total, len(units),
          sum(1 for u in units if u["bad"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
