"""音频抽取 + 能量包络（用于定位静音、判断剪辑边界）"""
from __future__ import annotations

import subprocess
import os

from rc_paths import ffmpeg_exe

import numpy as np
import soundfile as sf

SR = 16000
HOP_MS = 10


def extract_audio(video_path: str, wav_path: str) -> str:
    d = os.path.dirname(wav_path)
    if d:
        os.makedirs(d, exist_ok=True)
    cmd = [ffmpeg_exe("ffmpeg"), "-y", "-i", video_path, "-vn", "-ac", "1",
           "-ar", str(SR), "-f", "wav", wav_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg 提取音频失败: " + r.stderr[-800:])
    return wav_path


def load_envelope(wav_path: str, hop_ms: int = HOP_MS):
    """返回 (每 hop_ms 的 RMS 能量数组, hop_ms, 总时长)"""
    y, sr = sf.read(wav_path, dtype="float32")
    hop = max(1, int(sr * hop_ms / 1000))
    n = (len(y) + hop - 1) // hop
    env = np.empty(n, dtype="float32")
    for i in range(n):
        seg = y[i * hop:min((i + 1) * hop, len(y))]
        env[i] = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
    return env, hop_ms, len(y) / sr


def smooth(env, k: int = 7):
    if k <= 1 or len(env) <= k:
        return env.copy()
    kernel = np.ones(k, dtype="float32") / k
    return np.convolve(env, kernel, mode="same")


def energy_at(env, hop_ms: int, t: float) -> float:
    i = int(round(t * 1000.0 / hop_ms))
    i = min(max(i, 0), len(env) - 1)
    return float(env[i])


def silence_runs(env, hop_ms: int, threshold: float, min_dur: float = 0.20):
    runs = []
    i = 0
    n = len(env)
    while i < n:
        if env[i] < threshold:
            j = i
            while j < n and env[j] < threshold:
                j += 1
            dur = (j - i) * hop_ms / 1000.0
            if dur >= min_dur:
                runs.append((i * hop_ms / 1000.0, j * hop_ms / 1000.0, dur))
            i = j
        else:
            i += 1
    return runs


def nearest_quiet_time(env, hop_ms, t, window, total):
    lo = max(0.0, t - window)
    hi = min(float(total), t + window)
    if hi <= lo:
        return t
    i0 = int(lo * 1000.0 / hop_ms)
    i1 = int(hi * 1000.0 / hop_ms)
    seg = env[i0:i1 + 1]
    if len(seg) == 0:
        return t
    k = int(np.argmin(seg))
    return (i0 + k) * hop_ms / 1000.0


def speech_level(env):
    """返回 (噪声底, 说话电平)"""
    if len(env) == 0:
        return 0.0, 0.0
    return float(np.percentile(env, 25)), float(np.percentile(env, 90))


def texture_stats(wav_path: str, hop_ms: int = HOP_MS, win_ms: int = 16):
    """每个 hop 的频谱平坦度（越接近 1 越像白噪声）和过零率（纯音很高）。

    普通话语音的平坦度 p99 约 0.55；咳嗽/键盘/杂音 0.8+；纯音提示音过零率高。
    """
    y, sr = sf.read(wav_path, dtype="float32")
    hop = max(1, int(sr * hop_ms / 1000))
    win = max(8, int(sr * win_ms / 1000))
    if len(y) < win:
        return np.zeros(0, dtype="float32"), np.zeros(0, dtype="float32")
    sw = np.lib.stride_tricks.sliding_window_view(y, win)[::hop]
    mag = np.abs(np.fft.rfft(sw, axis=1))[:, 1:]
    flat = np.exp(np.mean(np.log(np.maximum(mag, 1e-9)), axis=1))
    flat = flat / np.maximum(1e-9, np.mean(mag, axis=1))
    zcr = np.sum(np.abs(np.diff(np.sign(sw), axis=1)) > 0, axis=1) / float(win)
    return flat.astype("float32"), zcr.astype("float32")


def moving_mean(a, k: int):
    if len(a) == 0 or k <= 1:
        return np.asarray(a, dtype="float64")
    arr = np.asarray(a, dtype="float64")
    c = np.cumsum(np.insert(arr, 0, 0.0))
    n = len(arr)
    half = k // 2
    lo = np.maximum(0, np.arange(n) - half)
    hi = np.minimum(n, np.arange(n) + half + 1)
    return (c[hi] - c[lo]) / (hi - lo)
