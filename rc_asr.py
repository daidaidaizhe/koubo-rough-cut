#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语音识别：faster-whisper 封装，输出带时间戳的词序列（中文普通话）。

GPU 需要 cuBLAS。如果系统里没有 cublas64_12.dll，自动退回 CPU int8。
"""
from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass

from faster_whisper import WhisperModel


def _enable_cublas():
    """把 pip 安装的 nvidia cublas 目录加入 DLL 搜索路径（Windows）。"""
    if not hasattr(os, "add_dll_directory") or sys.platform != "win32":
        return
    site = os.path.dirname(os.__file__)
    cands = glob.glob(os.path.join(site, "site-packages", "nvidia", "cublas", "lib"))
    cands += glob.glob(os.path.join(site, "nvidia", "cublas", "lib"))
    for c in cands:
        if os.path.isdir(c):
            try:
                os.add_dll_directory(c)
            except Exception:
                pass


_enable_cublas()


def normalize_token(s):
    out = []
    for ch in s:
        if ch.isalnum() or 0x4E00 <= ord(ch) <= 0x9FFF:
            out.append(ch)
    return "".join(out)


@dataclass
class Word:
    text: str
    norm: str
    start: float
    end: float
    seg_id: int


class ASR:
    def __init__(self, model_name="large-v3", device="auto", language="zh", vad=True):
        self.model_name = model_name
        self.language = language
        self.vad = vad
        self.device_pref = device
        self._model = None
        self.device_used = "cpu"
        self.compute_type = "int8"

    def _load(self):
        if self._model is not None:
            return self._model
        attempts = []
        if self.device_pref in ("auto", "cuda"):
            attempts.append(("cuda", "float16"))
        attempts.append(("cpu", "int8"))
        last = None
        for dev, ct in attempts:
            try:
                self._model = WhisperModel(self.model_name, device=dev, compute_type=ct)
                self.device_used = dev
                self.compute_type = ct
                return self._model
            except Exception as exc:
                last = exc
        raise RuntimeError("ASR 模型加载失败: " + str(last))

    def _kwargs(self):
        return dict(
            language=self.language,
            task="transcribe",
            word_timestamps=True,
            vad_filter=bool(self.vad),
            vad_parameters={"threshold": 0.4, "min_silence_duration_ms": 400},
            beam_size=1,
            temperature=0.0,
            # 长音频里 Whisper 一旦进入重复循环（"就业足够就业足够..."），
            # 依赖上一句文本会让循环持续扩散；关掉它可显著减少这种幻觉。
            condition_on_previous_text=False,
        )

    def _collect(self, segments):
        words = []
        segs = []
        for sid, seg in enumerate(segments):
            segs.append({"id": sid, "start": float(seg.start), "end": float(seg.end),
                       "text": (seg.text or "").strip()})
            for w in (seg.words or []):
                raw = (w.word or "").strip()
                if not raw:
                    continue
                norm = normalize_token(raw)
                if not norm:
                    continue
                words.append({"text": raw, "norm": norm, "s": float(w.start), "e": float(w.end), "sid": sid})
        return words, segs

    def transcribe(self, wav_path):
        last = None
        for _ in range(2):
            model = self._load()
            try:
                segments, _info = model.transcribe(wav_path, **self._kwargs())
                return self._collect(segments)
            except Exception as exc:
                last = exc
                if self.device_used == "cuda":
                    self._model = WhisperModel(self.model_name, device="cpu",
                                             compute_type="int8")
                    self.device_used = "cpu"
                    self.compute_type = "int8"
                    continue
                raise
        raise RuntimeError("ASR 失败: " + str(last))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "work/audio_16k.wav"
    name = sys.argv[2] if len(sys.argv) > 2 else "large-v3"
    a = ASR(model_name=name)
    words, segs = a.transcribe(path)
    print("device:", a.device_used, a.compute_type)
    print("words:", len(words), "segments:", len(segs))
    for w in words[:20]:
        print("%.2f %.2f %s" % (w.start, w.end, w.text))
