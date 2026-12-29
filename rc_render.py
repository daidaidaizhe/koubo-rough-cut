#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 ffmpeg 把保留的片段拼成一个 MP4。"""
from __future__ import annotations

import json
import subprocess

from rc_paths import ffmpeg_exe

_NVENC_CACHE = None


def nvenc_available():
    global _NVENC_CACHE
    if _NVENC_CACHE is not None:
        return _NVENC_CACHE
    r = subprocess.run(
        [ffmpeg_exe("ffmpeg"), "-hide_banner", "-f", "lavfi", "-i",
         "testsrc=duration=1:size=320x240:rate=30", "-c:v", "h264_nvenc",
         "-f", "null", "-"], capture_output=True, text=True)
    _NVENC_CACHE = r.returncode == 0
    return _NVENC_CACHE


def probe(path):
    r = subprocess.run([ffmpeg_exe("ffprobe"), "-v", "quiet", "-print_format", "json",
                       "-show_format", "-show_streams", path],
                      capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {}


def has_audio(path):
    info = probe(path)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def duration(path):
    info = probe(path)
    return float(info.get("format", {}).get("duration", 0.0))


def _graph(kept, fade=0.012, audio=True):
    parts = []
    for i, (s, e) in enumerate(kept):
        parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}]")
        if audio:
            dur = max(0.0, e - s)
            f = min(fade, dur / 2.0)
            a = f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS"
            if len(kept) > 1 and f > 0:
                a += f",afade=t=in:st=0:d={f:.3f},afade=t=out:st={max(0.0, dur - f):.3f}:d={f:.3f}"
            parts.append(a + f"[a{i}]")
    if audio:
        concat = "".join(f"[v{i}][a{i}]" for i in range(len(kept)))
        parts.append(concat + f"concat=n={len(kept)}:v=1:a=1[outv][outa]")
        return ";".join(parts), "[outv]", "[outa]"
    parts.append("".join(f"[v{i}]" for i in range(len(kept))) + f"concat=n={len(kept)}:v=1:a=0[outv]")
    return ";".join(parts), "[outv]", None


def render(video_path, kept, out_path, total=None, audio=True, extra_args=None,
           log_path=None, fps=None):
    if not kept:
        raise ValueError("没有保留片段")
    whole = total is not None and kept[0][0] <= 0.02 and kept[-1][1] >= total - 0.02 and len(kept) == 1
    cmd = [ffmpeg_exe("ffmpeg"), "-y", "-hide_banner", "-i", video_path]
    if whole:
        cmd += ["-c", "copy", "-movflags", "+faststart"]
    else:
        graph, vmap, amap = _graph(kept, audio=audio)
        cmd += ["-filter_complex", graph, "-map", vmap]
        if amap:
            cmd += ["-map", amap]
        codec = "h264_nvenc" if nvenc_available() else "libx264"
        if codec == "h264_nvenc":
            cmd += ["-c:v", "h264_nvenc", "-cq", "23", "-preset", "medium"]
        else:
            cmd += ["-c:v", "libx264", "-crf", "21", "-preset", "medium"]
        if audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart"]
        if fps:
            cmd += ["-r", str(fps)]
    if extra_args:
        cmd += list(extra_args)
    cmd.append(out_path)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if log_path:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + r.stderr)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg 渲染失败:\n" + r.stderr[-1200:])
    return out_path
