#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""路径解析：打包成 exe 后 __file__ 不可靠，这里统一处理模型目录与 ffmpeg。"""
from __future__ import annotations

import os
import shutil
import sys

APP_NAME = "口播粗剪"
_FF_CACHE = {}


def app_root():
    """exe 所在目录（打包后）或脚本目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def bundled_dir():
    """onefile 打包时解压出来的临时目录（--add-binary 的文件在这里）。"""
    return getattr(sys, "_MEIPASS", None)


def model_roots():
    roots = []
    env = os.environ.get("ROUGHCUT_MODEL_DIR")
    if env:
        roots.append(env)
    roots.append(os.path.join(app_root(), "models"))
    roots.append(os.path.join(os.getcwd(), "models"))
    roots.append(os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")),
                             "roughcut", "models"))
    seen, out = set(), []
    for r in roots:
        r = os.path.abspath(r)
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def model_dir(name, root=None):
    if root:
        return os.path.join(root, "faster-whisper-" + name)
    for r in model_roots():
        d = os.path.join(r, "faster-whisper-" + name)
        if _ready(d):
            return d
    for r in model_roots():
        if _writable(r):
            return os.path.join(r, "faster-whisper-" + name)
    return os.path.join(model_roots()[0], "faster-whisper-" + name)


def _ready(d):
    req = ["config.json", "model.bin", "tokenizer.json", "preprocessor_config.json"]
    return all(os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 100
               for f in req)


def _writable(d):
    try:
        os.makedirs(d, exist_ok=True)
        t = os.path.join(d, ".rc_write_test")
        with open(t, "w") as f:
            f.write("x")
        os.remove(t)
        return True
    except Exception:
        return False


def ffmpeg_exe(name="ffmpeg"):
    """查找 ffmpeg/ffprobe：环境变量 -> exe 同目录 -> 打包内嵌 -> PATH。"""
    if name in _FF_CACHE:
        return _FF_CACHE[name]
    exe = name + (".exe" if sys.platform == "win32" else "")
    cands = [os.environ.get("ROUGHCUT_" + name.upper())]
    cands.append(os.path.join(app_root(), exe))
    cands.append(os.path.join(app_root(), "bin", exe))
    if bundled_dir():
        cands.append(os.path.join(bundled_dir(), exe))
    cands.append(shutil.which(name))
    for c in cands:
        if c and os.path.exists(c):
            _FF_CACHE[name] = c
            return c
    raise RuntimeError("找不到 %s。请把 %s 放在软件同目录，或安装 ffmpeg 并加入 PATH。" % (name, exe))
