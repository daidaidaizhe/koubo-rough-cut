#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""口播粗剪（图形界面）——双击 exe 直接运行。

流程：选择口播视频 -> 分析（语音识别 + 规则检测） -> 核对/勾选剪辑点 -> 渲染 MP4
"""
from __future__ import annotations

import io
import os
import queue
import subprocess
import sys
import threading
import time
import traceback

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from rc_cuts import kept_segments
from rc_models import ensure_model, model_dir
from rc_paths import app_root, ffmpeg_exe
from rc_pipeline import analyze
from rc_render import duration, has_audio, render
from rc_rules import Config

KIND_CN = {
    "silence": "停顿",
    "noise": "杂音",
    "filler": "口癖",
    "repeat": "重复",
    "self_correct": "自我纠正",
    "restart": "重起",
}
TIER_CN = {"auto": "自动剪", "suggest": "建议剪"}


def fmt(t):
    return "%02d:%05.2f" % (int(t // 60), t % 60)


class Gui:
    def __init__(self, root):
        self.root = root
        self.plan = None
        self.busy = False
        self.video = None
        self.out = None
        self.workdir = os.path.join(app_root(), "roughcut_work")
        os.makedirs(self.workdir, exist_ok=True)
        self.events = queue.Queue()

        root.title("口播粗剪 - 中文口播自动粗剪")
        root.geometry("1020x720")

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        top.grid_columnconfigure(1, weight=1)
        self.video_var = tk.StringVar()
        self.out_var = tk.StringVar()
        ttk.Label(top, text="视频文件").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.video_var).grid(row=0, column=1, sticky="ew")
        ttk.Button(top, text="选择视频...", command=self.pick_video).grid(row=0, column=2)
        ttk.Label(top, text="输出文件").grid(row=1, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.out_var).grid(row=1, column=1, sticky="ew")
        ttk.Button(top, text="保存位置...", command=self.pick_output).grid(row=1, column=2)

        opt = ttk.Frame(root, padding=8)
        opt.pack(fill="x")
        self.model_var = tk.StringVar(value="large-v3")
        self.pause_var = tk.StringVar(value="1.2")
        self.keep_var = tk.StringVar(value="0.5")
        self.filler_var = tk.StringVar(value="strict")
        self.noise_var = tk.BooleanVar(value=True)
        self.env_var = tk.BooleanVar(value=True)
        ttk.Label(opt, text="模型").grid(row=0, column=0)
        ttk.Combobox(opt, textvariable=self.model_var, state="readonly",
                     values=["large-v3", "large-v3-turbo", "medium"]).grid(row=0, column=1)
        ttk.Label(opt, text="停顿>几秒才剪").grid(row=0, column=2)
        ttk.Entry(opt, textvariable=self.pause_var, width=6).grid(row=0, column=3)
        ttk.Label(opt, text="剪后保留几秒").grid(row=0, column=4)
        ttk.Entry(opt, textvariable=self.keep_var, width=6).grid(row=0, column=5)
        ttk.Label(opt, text="口癖").grid(row=0, column=6)
        ttk.Combobox(opt, textvariable=self.filler_var, state="readonly",
                     values=["strict", "loose", "off"]).grid(row=0, column=7)
        ttk.Checkbutton(opt, text="检测杂音", variable=self.noise_var).grid(row=0, column=8)
        ttk.Checkbutton(opt, text="检测整句重说", variable=self.env_var).grid(row=0, column=9)
        self.model_status = ttk.Label(opt, text="")
        self.model_status.grid(row=1, column=0, columnspan=10, sticky="w")

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="开始分析", command=self.start_analysis).grid(row=0, column=0)
        ttk.Button(bar, text="渲染 MP4", command=self.start_render).grid(row=0, column=1)
        ttk.Button(bar, text="试听选中剪辑点", command=self.preview_selected).grid(row=0, column=2)
        ttk.Button(bar, text="全选建议项", command=self.select_all).grid(row=0, column=3)
        ttk.Button(bar, text="只留自动项", command=self.auto_only).grid(row=0, column=4)
        ttk.Button(bar, text="打开逐句字幕", command=self.open_transcript).grid(row=0, column=5)
        self.status = ttk.Label(bar, text="等待选择视频")
        self.status.grid(row=1, column=0, columnspan=6, sticky="w")

        list_frame = ttk.Frame(root, padding=6)
        list_frame.pack(fill="both", expand=True)
        cols = ("sel", "span", "kind", "why", "conf", "tier")
        self.tree = ttk.Treeview(list_frame, columns=cols, show="headings", height=14)
        for c, w in zip(cols, (40, 120, 90, 400, 70, 80)):
            self.tree.column(c, width=w, anchor="w")
        self.tree.heading("sel", text="剪")
        self.tree.heading("span", text="时间")
        self.tree.heading("kind", text="类型")
        self.tree.heading("why", text="依据")
        self.tree.heading("conf", text="置信度")
        self.tree.heading("tier", text="级别")
        self.tree.tag_configure("auto", background="#e8f5e9")
        self.tree.tag_configure("suggest", background="#fff6e5")
        self.tree.tag_configure("off", background="#f4f4f4", foreground="#888")
        self.tree.bind("<Double-1>", self.toggle_row)
        scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(fill="both", expand=True, side="left")
        scroll.pack(side="right", fill="y")

        self.log_text = tk.Text(root, height=8, font=("Consolas", 9), background="#fbfbfb")
        self.log_text.pack(fill="x", padx=12, pady=8)
        try:
            self.logfile = open(os.path.join(self.workdir, "gui_log.txt"), "a", encoding="utf-8")
        except Exception:
            self.logfile = None

        sys.stdout = self._Stream(self)
        sys.stderr = self._Stream(self)
        self.root.after(250, self._poll)
        self._refresh_model_status()

    class _Stream(io.TextIOBase):
        def __init__(self, gui):
            self.gui = gui

        def write(self, s):
            if s:
                self.gui.events.put(("log", s))
                if self.gui.logfile:
                    try:
                        self.gui.logfile.write(s)
                        self.gui.logfile.flush()
                    except Exception:
                        pass
            return len(s)

    def _poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                if ev[0] == "log":
                    self.log_text.insert("end", ev[1])
                    self.log_text.see("end")
                elif ev[0] == "analysis_done":
                    self.on_analysis_done(ev[1])
                elif ev[0] == "render_done":
                    self.on_render_done(ev[1])
                elif ev[0] == "error":
                    self.busy = False
                    self.status.configure(text="失败: " + ev[1])
                    messagebox.showerror("出错", ev[1])
        except queue.Empty:
            pass
        self.root.after(250, self._poll)

    def note(self, s):
        self.events.put(("log", s + chr(10)))

    def _refresh_model_status(self):
        name = self.model_var.get()
        d = model_dir(name)
        binp = os.path.join(d, "model.bin")
        if os.path.exists(binp):
            self.model_status.configure(text="模型就绪: %s (%.1f MB)" % (d, os.path.getsize(binp) / 1e6))
        else:
            self.model_status.configure(text="模型未找到，首次分析时会自动下载 -> " + d)
        try:
            ffmpeg_exe("ffmpeg")
        except Exception as exc:
            self.model_status.configure(text=str(exc))

    def pick_video(self):
        p = filedialog.askopenfilename(title="选择口播视频",
                                       filetypes=[("视频", "*.mp4 *.mov *.mkv *.m4v *.avi *.mts"),
                                                  ("所有文件", "*.*")])
        if p:
            self.video_var.set(p)
            self.out_var.set(os.path.splitext(p)[0] + "_粗剪.mp4")

    def pick_output(self):
        p = filedialog.asksaveasfilename(title="保存成片", defaultextension=".mp4",
                                        filetypes=[("MP4", "*.mp4")])
        if p:
            self.out_var.set(p)

    def _settings(self):
        return Config(pause_threshold=float(self.pause_var.get() or 1.2),
                      pause_keep=float(self.keep_var.get() or 0.5),
                      filler_mode=self.filler_var.get(),
                      noise_mode="on" if self.noise_var.get() else "off",
                      envelope_repeat=self.env_var.get(),
                      min_edge_silence=0.25)

    def start_analysis(self):
        if self.busy:
            messagebox.showinfo("请稍候", "正在处理，请等待当前任务完成。")
            return
        video = self.video_var.get().strip()
        if not video or not os.path.exists(video):
            messagebox.showerror("缺少视频", "请先选择视频文件。")
            return
        out = self.out_var.get().strip() or (os.path.splitext(video)[0] + "_粗剪.mp4")
        self.out = out
        self.video = video
        self.busy = True
        self.status.configure(text="分析中...（纯 CPU 大约需要视频时长的 1-2 倍时间）")
        threading.Thread(target=self._analyze, args=(video, self.model_var.get()), daemon=True).start()

    def _analyze(self, video, model_name):
        t0 = time.time()
        try:
            self.note("准备模型 " + model_name + " ...")
            ensure_model(model_name, progress=lambda s: self.events.put(("log", s + chr(10))))
            cache = os.path.join(self.workdir, os.path.basename(video) + "_" + model_name + ".asr.json")
            plan = analyze(video, self._settings(), model_name, "auto", self.workdir, cache)
            self.events.put(("analysis_done", (video, plan, time.time() - t0)))
        except Exception as exc:
            self.events.put(("log", traceback.format_exc() + chr(10)))
            self.events.put(("error", str(exc)))

    def _row_values(self, m):
        tag = "auto" if m["selected"] else ("suggest" if m["tier"] == "suggest" else "off")
        return (tag, "剪" if m["selected"] else "·",
                "%s - %s" % (fmt(m["start"]), fmt(m["end"])),
                KIND_CN.get(m["kind"], m["kind"]),
                "; ".join(m["reasons"])[:150],
                "%.2f" % m["confidence"],
                TIER_CN.get(m["tier"], m["tier"]))

    def _fill_tree(self):
        self.tree.delete(*self.tree.get_children())
        for m in self.plan["cuts"]:
            tag, vals = self._row_values(m)[0], self._row_values(m)[1:]
            self.tree.insert("", "end", iid=str(m["cid"]), values=vals, tags=(tag,))

    def on_analysis_done(self, payload):
        video, plan, dt = payload
        self.plan = plan
        self.video = video
        self._fill_tree()
        n_auto = sum(1 for m in plan["cuts"] if m["selected"])
        removed = sum(m["end"] - m["start"] for m in plan["cuts"] if m["selected"])
        self.status.configure(text="分析 %.1fs | 说话岛 %d 段 | 剪辑点 %d 处（自动 %d，建议 %d） | 剪掉 %.1fs | 成片约 %.1fs"
                              % (dt, len(plan["islands"]), len(plan["cuts"]), n_auto,
                                 len(plan["cuts"]) - n_auto, removed, plan["total"] - removed))
        self.busy = False
        self.note("双击列表中的行可以勾选或取消。确认后点击“渲染 MP4”。")
        tp = os.path.join(self.workdir, "transcript.txt")
        if os.path.exists(tp):
            self.note("逐句字幕: " + tp)

    def toggle_row(self, event):
        row = self.tree.identify_row(event.y)
        if not row or not self.plan:
            return
        for m in self.plan["cuts"]:
            if str(m["cid"]) == row:
                m["selected"] = not m["selected"]
                tag, vals = self._row_values(m)[0], self._row_values(m)[1:]
                self.tree.item(row, values=vals, tags=(tag,))
                break
        removed = sum(m["end"] - m["start"] for m in self.plan["cuts"] if m["selected"])
        self.status.configure(text="选中 %d 处 | 剪掉 %.1fs | 成片约 %.1fs"
                              % (sum(1 for m in self.plan["cuts"] if m["selected"]),
                                 removed, self.plan["total"] - removed))

    def select_all(self):
        if not self.plan:
            return
        for m in self.plan["cuts"]:
            m["selected"] = True
        self._fill_tree()

    def auto_only(self):
        if not self.plan:
            return
        for m in self.plan["cuts"]:
            m["selected"] = m["tier"] == "auto"
        self._fill_tree()

    def start_render(self):
        if not self.plan:
            messagebox.showinfo("先分析", "请先点击“开始分析”。")
            return
        if self.busy:
            messagebox.showinfo("请稍候", "正在处理，请等待当前任务完成。")
            return
        out = self.out or (os.path.splitext(self.video)[0] + "_粗剪.mp4")
        kept = kept_segments(self.plan["cuts"], self.plan["total"], blocks=self.plan["blocks"])[1]
        if not kept:
            messagebox.showerror("没有保留片段", "剪辑点过多，请取消一些勾选。")
            return
        self.busy = True
        self.status.configure(text="渲染中... 保留 %d 段" % len(kept))
        threading.Thread(target=self._render, args=(self.video, kept, out), daemon=True).start()

    def _render(self, video, kept, out):
        t0 = time.time()
        try:
            render(video, kept, out, total=self.plan["total"], audio=has_audio(video),
                   log_path=os.path.join(self.workdir, "render.log"))
            self.events.put(("render_done", (out, duration(out), time.time() - t0)))
        except Exception as exc:
            self.events.put(("log", traceback.format_exc() + chr(10)))
            self.events.put(("error", str(exc)))

    def on_render_done(self, payload):
        out, dur, dt = payload
        self.busy = False
        self.status.configure(text="完成: %s  时长 %.1fs (渲染 %.1fs)" % (out, dur, dt))
        self.note("已生成 " + out)
        messagebox.showinfo("完成", "成片已生成: " + out + chr(10) + "时长 %.1f 秒" % dur)

    def preview_selected(self):
        sel = self.tree.selection()
        if not sel or not self.plan:
            messagebox.showinfo("提示", "先单击选中一行剪辑点，再点击试听。")
            return
        m = self.plan["cuts"][int(sel[0])]
        clip = os.path.join(self.workdir, "preview_%d.mp4" % m["cid"])
        try:
            subprocess.run([ffmpeg_exe("ffmpeg"), "-y", "-hide_banner", "-i", self.video,
                            "-ss", "%.3f" % m["start"], "-to", "%.3f" % m["end"],
                            "-c", "copy", clip], capture_output=True, text=True)
            os.startfile(clip)
        except Exception as exc:
            messagebox.showerror("试听失败", str(exc))

    def open_transcript(self):
        tp = os.path.join(self.workdir, "transcript.txt")
        if os.path.exists(tp):
            os.startfile(tp)
        else:
            messagebox.showinfo("提示", "还没有字幕文件，先运行分析。")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and "--gui" not in argv:
        if sys.stdout is None:
            lp = os.path.join(app_root(), "roughcut_log.txt")
            sys.stdout = open(lp, "w", encoding="utf-8")
            sys.stderr = open(lp, "a", encoding="utf-8")
        from roughcut import main as cli_main
        rc = cli_main(argv)
        try:
            sys.stdout.flush()
        except Exception:
            pass
        return rc
    root = tk.Tk()
    Gui(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
