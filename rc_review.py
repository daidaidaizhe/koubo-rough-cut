#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本地审阅界面：逐条确认剪辑点，点击渲染后生成成片。

浏览器打开 http://127.0.0.1:8000 ：勾选要剪的段落，最后点"应用并渲染"。
"""
from __future__ import annotations

import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

from rc_cuts import kept_segments
from rc_render import duration, has_audio, render

PAGE = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>粗剪审阅</title>
<style>
 body{font-family:system-ui,sans-serif;margin:24px;color:#222;background:#f6f7f9}
 h1{font-size:18px}
 .row{display:flex;align-items:center;gap:10px;padding:8px 10px;border:1px solid #d7dbe0;
      border-radius:6px;background:#fff;margin-bottom:6px}
 .row.auto{border-left:4px solid #2563eb}
 .row.sug{border-left:4px solid #f0a202}
 .btn{padding:8px 14px;border-radius:6px;border:1px solid #2563eb;background:#2563eb;color:#fff;cursor:pointer}
 .mini{font-size:12px;color:#555;background:#eef2f7;border:1px solid #d7dbe0;border-radius:4px;padding:4px 8px;cursor:pointer}
 video{width:100%;max-width:640px;border-radius:8px}
 #status{margin-top:12px;padding:10px;background:#fff;border:1px solid #d7dbe0;border-radius:6px}
</style>
</head>
<body>
<h1>粗剪审阅 · __NAME__</h1>
<video id="v" src="/video" controls></video>
<p>原始时长 __TOTAL__ 秒 · 当前勾选剪掉 __SEL__ 秒 · 成片约 __LEFT__ 秒</p>
<p class="mini">蓝色 = 高置信自动剪；橙色 = 建议剪，需要你确认。点"试听"跳到该处前 1.5 秒。</p>
<div id="list"></div>
<button class="btn" id="apply">应用并渲染 MP4</button>
<div id="status"></div>
<script>
const CUTS = __CUTS__;
const list = document.getElementById("list");
CUTS.forEach(c => {
  const div = document.createElement("div");
  div.className = "row " + (c.tier === "auto" ? "auto" : "sug");
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = c.selected;
  cb.dataset.id = c.cid;
  const info = document.createElement("span");
  info.textContent = c.start.toFixed(2) + "s → " + c.end.toFixed(2) + "s  [" + c.kind + "] " + c.reason;
  const jump = document.createElement("button");
  jump.className = "mini";
  jump.textContent = "试听";
  jump.onclick = () => { const v = document.getElementById("v"); v.currentTime = Math.max(0, c.start - 1.5); v.play(); };
  div.appendChild(cb); div.appendChild(info); div.appendChild(jump);
  list.appendChild(div);
});
document.getElementById("apply").onclick = async () => {
  const sel = Array.from(document.querySelectorAll("input[type=checkbox]"))
        .filter(x => x.checked).map(x => Number(x.dataset.id));
  const st = document.getElementById("status");
  st.textContent = "渲染中 ...";
  const r = await fetch("/apply", {method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({selected: sel})});
  const j = await r.json();
  st.textContent = j.ok ? ("已生成 " + j.out + "，时长 " + j.duration + " 秒") : ("渲染失败: " + j.error);
};
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    video = None
    cuts = None
    out_path = None
    total = 0.0
    workdir = ""

    def log_message(self, *args):
        pass

    def _text(self, code, s, ctype="text/plain; charset=utf-8"):
        body = s.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path):
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        if rng:
            try:
                a, b = rng.replace("bytes=", "").split("-")
                start = int(a)
                end = int(b) if b else size - 1
                end = min(end, size - 1)
            except Exception:
                start, end = 0, size - 1
            if start > end:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", "bytes %d-%d" % (start, end))
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            sel = sum(m["end"] - m["start"] for m in self.cuts if m["selected"])
            html = PAGE.replace("__NAME__", os.path.basename(self.video))
            html = html.replace("__TOTAL__", "%.1f" % self.total)
            html = html.replace("__SEL__", "%.1f" % sel)
            html = html.replace("__LEFT__", "%.1f" % (self.total - sel))
            html = html.replace("__CUTS__", json.dumps(self.cuts, ensure_ascii=False))
            self._text(200, html, "text/html; charset=utf-8")
        elif self.path.startswith("/video"):
            self._file(self.video)
        elif self.path.startswith("/result"):
            if self.out_path and os.path.exists(self.out_path):
                self._file(self.out_path)
            else:
                self._text(404, "还没有渲染")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/apply":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}")
            selected = set(int(x) for x in data.get("selected", []))
            for m in self.cuts:
                m["selected"] = m["cid"] in selected
            _sel, kept = kept_segments(self.cuts, self.total)
            render(self.video, kept, self.out_path, total=self.total,
                   audio=has_audio(self.video),
                   log_path=os.path.join(self.workdir, "render.log"))
            self._text(200, json.dumps({"ok": True, "out": self.out_path,
                                       "duration": duration(self.out_path)}))
        except Exception as exc:
            self._text(200, json.dumps({"ok": False, "error": str(exc)}))


def serve(video, cuts, out_path, total, workdir, port=8000):
    Handler.video = video
    Handler.cuts = cuts
    Handler.out_path = out_path
    Handler.total = total
    Handler.workdir = workdir
    url = "http://127.0.0.1:%d" % port
    print("审阅界面: " + url + "   (Ctrl+C 退出)")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    srv = HTTPServer(("127.0.0.1", port), Handler)
    srv.serve_forever()
