#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模型下载：默认走 ModelScope 镜像（HuggingFace 国内经常不通）。

也可以手动把 faster-whisper 的模型文件放到 outputs/roughcut/models/faster-whisper-<name>/ 下。
"""
from __future__ import annotations

import os
import sys
import time

import requests

from rc_paths import model_dir as _model_dir

MIRRORS = [
    "https://modelscope.cn/models/Systran/faster-whisper-{name}/resolve/main/",
    "https://hf-mirror.com/Systran/faster-whisper-{name}/resolve/main/",
]
FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.json",
         "preprocessor_config.json"]
REQUIRED = ["config.json", "model.bin", "tokenizer.json", "preprocessor_config.json"]


def model_dir(name, root=None):
    return _model_dir(name, root)


def is_ready(d):
    return all(os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 100
               for f in REQUIRED)


def ensure_model(name, root=None, quiet=False, progress=None):
    d = model_dir(name, root)
    if is_ready(d):
        return d
    os.makedirs(d, exist_ok=True)
    errors = []
    for base in MIRRORS:
        ok = True
        for f in FILES:
            p = os.path.join(d, f)
            if os.path.exists(p) and os.path.getsize(p) > 100:
                continue
            url = base.format(name=name) + f
            if not quiet:
                print(f"下载 {f} ...", flush=True)
            try:
                r = requests.get(url, timeout=180, stream=True,
                                 headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code != 200:
                    ok = False
                    errors.append(f"{url} -> HTTP {r.status_code}")
                    break
                n = 0
                total = int(r.headers.get("Content-Length", 0))
                tmp = p + ".part"
                last = 0.0
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size = 1 << 20):
                        fh.write(chunk)
                        n += len(chunk)
                        if progress and (time.time() - last) > 1.0:
                            last = time.time()
                            pct = 100.0 * n / total if total else 0.0
                            progress("%s %.1f/%.1f MB (%d%%)" % (f, n / 1e6, total / 1e6, pct))
                os.replace(tmp, p)
                if not quiet:
                    print(f"  {f} 完成 ({n / 1e6:.1f} MB)", flush=True)
            except Exception as exc:
                ok = False
                errors.append(f"{url} -> {exc}")
                break
        if ok and is_ready(d):
            return d
    raise RuntimeError("模型下载失败：\n" + "\n".join(errors) +
                       "\n可以手动下载 faster-whisper-" + name + " 到 " + d)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "large-v3"
    t0 = time.time()
    print(ensure_model(name))
    print("耗时", round(time.time() - t0, 1), "s")
