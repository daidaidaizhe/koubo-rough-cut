#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""口播粗剪评测集 3：约 4 分钟真人普通话 + 植入缺陷（停顿/整句重复/重起句/口癖/改口/杂音）。

用法: python outputs/roughcut/tests/make_real_test3.py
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
OUT_WAV = "work/real3_talk.wav"
OUT_MP4 = "work/real3_talk.mp4"
OUT_GT = "work/real3_truth.json"
SR = 16000
VOICE = "Microsoft Huihui Desktop"
PS1 = "work/tts_speak.ps1"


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


def tts(text, out_wav):
    txt = os.path.abspath(out_wav + ".txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(text)
    lines = [
        "Add-Type -AssemblyName System.Speech",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "$s.SelectVoice('" + VOICE + "')",
        "$s.SetOutputToWaveFile('" + os.path.abspath(out_wav) + "')",
        "$t = Get-Content -Raw -Encoding UTF8 '" + txt + "'",
        "$s.Speak($t)",
    ]
    with open(PS1, "w", encoding="utf-8") as f:
        f.write(chr(10).join(lines))
    r = subprocess.run(["powershell", "-NoProfile", "-File", PS1], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError("TTS failed: " + (r.stderr or r.stdout)[-300:])
    tmp = out_wav + ".16k.wav"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-i", out_wav, "-ar", str(SR), tmp],
                   capture_output=True)
    x, sr = sf.read(tmp)
    return trim_silence(np.asarray(x, dtype=np.float32))


def noise_burst(n, kind, rng):
    n = max(1, int(n))
    t = np.arange(n) / SR
    if kind == "cough":
        x = rng.standard_normal(n).astype(np.float32)
        env = np.hanning(n) * (1.0 - np.arange(n) / n * 0.4)
        return (x * env * 0.22).astype(np.float32)
    if kind == "static":
        x = rng.standard_normal(n).astype(np.float32)
        env = np.minimum(1.0, np.minimum(t / 0.08, (n / SR - t) / 0.08))
        return (x * env * 0.16).astype(np.float32)
    tone = np.sin(2 * np.pi * 1800 * t).astype(np.float32)
    env = np.minimum(1.0, np.minimum(t / 0.05, (n / SR - t) / 0.05))
    return (tone * env * 0.25).astype(np.float32)


def main():
    import pyarrow.parquet as pq
    t = pq.read_table(PARQUET).to_pydict()
    by_sp = {}
    for i in range(len(t["audio"])):
        a = t["audio"][i]
        b = a["bytes"] if isinstance(a, dict) else a
        x, sr = sf.read(io.BytesIO(b))
        c = trim_silence(resample(np.asarray(x, dtype=np.float32), sr))
        by_sp.setdefault(t["speaker"][i], []).append({"text": t["chinese_text"][i] or "", "x": c})
    pool = []
    for sp, lst in sorted(by_sp.items(), key=lambda kv: -len(kv[1]))[:3]:
        pool.extend(c for c in lst if len(c["x"]) / SR > 2.0)
    print("pool clips %d total %.1fs speaker %s" % (len(pool), sum(len(c["x"]) / SR for c in pool), sp))

    rng = np.random.default_rng(7)
    units, audio = [], []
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

    def clean():
        nonlocal used
        c = pool[used % len(pool)]
        used += 1
        add("clean", False, c["x"], c["text"], [])
        return c

    def pause(d):
        add("pause", True, sil(d), "", [[cursor, cursor + d - 0.5]])

    def gap(d):
        add("gap", False, sil(d), "", [])

    def noise(d, kind):
        arr = noise_burst(d * SR, kind, rng)
        add("noise", True, arr, "(杂音 %.2fs)" % dur(arr), [[cursor, cursor + dur(arr)]])

    def repeat(arr, text, note):
        add("repeat", True, arr, text + note, [[cursor, cursor + dur(arr)]])

    def say(text, kind, note=""):
        arr = tts(text, "work/tts3_%d.wav" % len(units))
        add(kind, True, arr, text + note, [[cursor, cursor + dur(arr)]])

    clean(); pause(2.2)
    c = clean(); repeat(c["x"], c["text"], " (整句重复)")
    pause(3.4)
    clean(); gap(0.35); say("嗯", "filler"); gap(0.35)
    clean(); noise(0.55, "cough")
    c = clean()
    cut = c["x"][:int(0.62 * len(c["x"]))]
    add("restart", True, cut, c["text"][:12] + " (重起句)", [[cursor, cursor + dur(cut)]])
    repeat(c["x"], c["text"], " (完整句)")
    pause(4.0)
    clean()
    c = clean()
    st = int(0.30 * len(c["x"]))
    frag = c["x"][st: st + int(0.9 * SR)]
    add("phrase_repeat", True, frag, "短语重复(中间片段)", [[cursor, cursor + dur(frag)]])
    clean()
    noise(1.3, "static")
    clean()
    gap(0.35); say("那个", "filler"); gap(0.35)
    pause(1.6)
    c = clean()
    arr = tts("说错了", "work/tts3_sc.wav")
    add("self_correct", True, np.concatenate([c["x"], arr]), c["text"] + " 说错了",
        [[cursor, cursor + len(c["x"]) / SR + len(arr) / SR]])
    clean()
    noise(0.4, "beep")
    clean()
    gap(0.45)
    pause(2.0)
    c = clean(); repeat(c["x"], c["text"], " (整句重复)")
    pause(1.4)
    clean()
    noise(0.85, "cough")
    clean()
    pause(3.0)
    clean()
    add("tail", True, sil(1.4), "", [[cursor, cursor + 1.4]])

    full = np.concatenate(audio)
    sf.write(OUT_WAV, full, SR)
    total = len(full) / SR
    cmd = ["ffmpeg", "-y", "-hide_banner", "-f", "lavfi", "-i",
           "color=c=0x202020:s=640x360:r=30:d=%.3f" % total, "-i", OUT_WAV,
           "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", "-b:a", "128k",
           "-shortest", OUT_MP4]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("ffmpeg 失败:", r.stderr[-400:])
        return 1
    json.dump({"duration": total, "pause_keep": 0.5, "units": units,
               "source": "KeSpeech 真人普通话 + 植入缺陷"},
              open(OUT_GT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("built %s %.2fs units=%d bad=%d" % (OUT_MP4, total, len(units),
          sum(1 for u in units if u["bad"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
