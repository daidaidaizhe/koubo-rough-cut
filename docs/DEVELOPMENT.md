# 中文口播自动粗剪软件：完整开发教程

配套成品：`口播粗剪.exe`（154 MB，双击运行），源码在当前仓库根目录。

这份教程讲「怎么造」，不是「怎么用」。代码片段都来自实际源码，阈值都是实测调出来的。先给结论：4 段带标注的测试视频共 78 个「该剪」点，命中 68 个（87% 召回）；62 个干净片段只有 1 个被误剪；纯 CPU large-v3 int8 处理 151.8 秒视频耗时 191 秒。

## 0. 环境

| 项 | 实际值 | 说明 |
|---|---|---|
| 系统 | Windows 10/11 x64 | 打包目标是 Windows exe |
| Python | 3.11.9 | 3.10~3.12 可用；3.13 与 ctranslate2 的兼容性需自己验证 |
| faster-whisper | 1.2.1 | 底层是 ctranslate2，CPU int8 可跑，不需要 torch |
| numpy / soundfile | 2.4.6 / 0.14.0 | 包络与谱特征计算 |
| PyInstaller | 6.22.3 | 打包成单文件 exe |
| ffmpeg | 自带一份 | 抽音频和渲染都依赖它 |

安装：

    pip install faster-whisper==1.2.1 numpy soundfile requests pyinstaller==6.22.3

Windows 的两个环境细节一开始就要处理，否则后面全是乱码和语法错误：

    $env:PYTHONUTF8 = "1"     # 控制台默认 GBK，Python 输出中文会崩
    # PowerShell 5.1 不支持 && ，用 ; 分隔命令

## 1. 先把问题边界定义清楚

粗剪只解决一件事：在时间轴上删掉不该保留的区间。不做转场、字幕、调色、BGM、画面裁剪。把边界写死有三个好处：判断可以只依赖音频信号（不需要理解画面），输出是一串可复核的区间，失败模式可量化（漏剪、误剪两个数字）。

整个项目只有一个核心数据结构，所有规则都产出它，所有下游都只读它：

    Cut(start, end, kind, reason, text, confidence, tier, i0, i1, cid)
    kind  = silence | noise | filler | repeat | self_correct | restart
    tier  = auto    # 高置信，默认剪
    tier  = suggest # 中等置信，默认不剪，人工勾选

这是最重要的设计决定：改规则不影响渲染，改渲染不影响规则，评测只需要读这一列表。

另一个前提是「剪」的代价不对称：误剪一段干净内容毁掉成片，漏剪只是多留一段停顿。所以置信度必须分层，而不是统一用一个阈值。每条规则要单独回答「我错了会有多糟」。

## 2. 技术选型，以及为什么

| 环节 | 选择 | 理由 |
|---|---|---|
| 语音识别 | faster-whisper (ctranslate2) | 逐词时间戳、CPU int8 可跑、不依赖 torch，exe 体积可控 |
| 时间轴 | 自己算 RMS 能量包络 | Whisper 的词时间戳在长静音后会提前 0.3~0.8 s，按词边界剪会吃掉相邻的词 |
| VAD | 默认关闭 | faster-whisper 的 vad_filter 会把停顿裁掉，停顿检测就没了；需要的是整条时间轴的 speech/silence 覆盖 |
| 渲染 | ffmpeg filter_complex 一次 trim/concat | 不做二次提取；无剪辑时走 -c copy 秒出成片 |
| 界面 | tkinter | 标准库自带，打包最简单，没有额外运行时 |
| 打包 | PyInstaller onefile + windowed | 双击直接运行；模型和 ffmpeg 放在 exe 旁边 |

## 3. 流水线与模块

    视频
      -> 抽音频 (16 kHz 单声道 wav)
      -> 能量时间轴 (10 ms 步长的 speech/silence 块)
      -> ASR (逐词时间戳)
      -> 词对齐到说话岛 + 剔除幻觉词
      -> 规则检测 (九条规则，产出 Cut)
      -> 边界吸附 + 同层合并
      -> 保留片段列表
      -> ffmpeg 渲染 MP4

模块划分，每个文件职责单一：

    rc_audio.py      抽音频、RMS 包络、谱平坦度、过零率
    rc_asr.py        faster-whisper 封装，词级时间戳，GPU/CPU 自动回退
    rc_models.py     模型下载（ModelScope 镜像优先，再 hf-mirror）+ 进度回调
    rc_paths.py      exe 冻结后的路径解析（模型目录、ffmpeg 位置）
    rc_timeline.py   能量时间轴 + 说话岛 + 单调 DP 词对齐 + 边界吸附
    rc_rules.py      九条规则 + Config
    rc_envelope.py   包络自相关找「整段重说」
    rc_cuts.py       边界精修、合并、算保留区间
    rc_render.py     ffmpeg 拼接，GPU 编码自动检测
    rc_pipeline.py   把上面串成 analyze()
    rc_review.py     浏览器逐条审阅（CLI 的 --review）
    gui.py           tkinter 界面，也是 exe 入口
    roughcut.py      命令行入口
    tests/           测试视频生成 + 离线评测

## 4. 关键实现

### 4.1 时间轴来自能量，不是来自 ASR

这是准确率的第一来源。16 kHz 音频按每 10 ms 算 RMS，得到包络；用分位数定义说话电平和静音底噪：

    level = percentile(env, 90)                      # 典型说话音量
    floor = median(v for v in env if v < level*0.3) # 静音底噪
    thr   = max(floor*4, 0.006)
    thr   = min(thr, level*0.25)

于是整条时间轴被覆盖成 speech / silence 块。能量决定「在哪里剪」，文本决定「剪不剪」：所有最终边界都吸附到能量边界，ASR 只负责内容判断。

说话岛用 merge_speech(max_gap=0.25)：被 0.25 秒以内短静音分隔的说话段合并成一个岛，否则一个词组会被切碎，词对齐会出错。

边界吸附：

    def snap_boundary(t, boundaries, max_shift=0.30):
        best, bd = None, max_shift
        for b in boundaries:
            d = abs(b - t)
            if d <= max_shift and d < bd:
                bd, best = d, b
        return best if best is not None else t

### 4.2 词对齐用单调 DP

不能按时间重叠直接分配词到岛：短杂音岛会把相邻句子的词吞进去，因为 Whisper 的词时间戳有漂移。代价函数以「词的时间窗与岛的重叠比例」为主，重叠超过 25% 很便宜，完全不重叠付出 0.6 + 距离的重代价：

    def cost(i, j):
        a, b = islands[j][1], islands[j][2]
        s, e = words[i]["s"], words[i]["e"]
        dur = max(0.05, e - s)
        ov = max(0.0, min(e, b) - max(s, a))
        if ov >= 0.25 * dur:
            return (dur - ov) / dur * 0.05
        m = (words[i]["s"] + words[i]["e"]) / 2.0
        d = 0.0 if a <= m <= b else min(abs(m - a), abs(m - b))
        return 0.6 + d

dp[i][j] 是前 i 个词分配到前 j 个岛的最小代价，词必须按顺序分配（单调）。对齐后做 anchor_words：把岛内词的时间整体平移到岛的真实边界，原始时间保留在 raw_s / raw_e，后面判断「词是否真的落在岛内」时要用原始值。

这一步看起来抽象，效果很直接：没有 DP 时，一个 0.3 秒的杂音岛会把下一句的头两个词吸走，整句重复规则随即判断错误。

### 4.3 剔除幻觉词

Whisper 在纯静音里会编造「谢谢」「说错了」这类词，中文尤其明显。判据：词覆盖区间的平均能量低于说话电平的 22% 即为不可信，直接丢弃。没有这一步，改口规则会把静音段当成「说错了」。

这条判据和规则解耦：drop_hallucinated() 在规则之前执行，所以所有规则看到的词都是可信词。

### 4.4 九条规则

| 规则 | 依据 | tier | 备注 |
|---|---|---|---|
| 停顿 / 开头结尾静音 | 能量低于阈值，时长 >= 1.2 s | auto | 保留 0.5 s，避免句子衔接突兀 |
| 整句重复 | 相邻两句文字 sim >= 0.80 | 间隔 <= 0.8 s 时 auto，否则 suggest | 句子单元由 ASR 句子段切分，比说话岛更细 |
| 词 / 短语重复 | 逐词滑动窗口，相等或 sim >= 0.85 | 相邻重复 auto，长间隔 suggest | 窗口最长 14 token，间隔 <= 3 s |
| 改口 | 标记词「不对/说错了/应该是/纠正/再来」 | auto | 剪从本句开头到标记词之前 |
| 重起句 | 前句是后句的前缀（>= 6 字符） | auto | 前句不是后句的完整重复才算 |
| 口癖 | 「嗯/呃/额/唔」等 | auto | 「那个/这个/就是」只在 loose 模式，且是 suggest |
| 整岛就是口癖 | 岛内所有词都是口癖 | 硬口癖 auto，软口癖 suggest | |
| 有声音没有文字 | 纹理像噪声则 auto，像语音则 suggest | 见 4.6 | 可能是正常说话被漏识别，不能直接剪 |
| 说话中间的杂音 | 谱平坦度 >= 0.70，或过零率高且稳定 | auto | 时长限制 0.25~3.0 s |

改口规则的两个细节。改口词可能是两个 token（「说」加「错了」），所以要同时试 w 和 w+1 的拼接：

    if w["norm"] in CORRECT_MARKERS:
        j_end = i
    elif w["norm"] + tokens[i+1]["norm"] in CORRECT_MARKERS:
        j_end = i + 1

句子起点靠标点回溯（. ! ? ;），最多回溯 12 个 token，并且不能跨说话岛。

词级重复和整句重复会同时命中同一区域，导致两处都被剪。用 whole_island() 判断：如果两处重复恰好各是一个完整说话岛，交给整句重复规则，词级规则跳过。

相似度用编辑距离，不依赖分词：

    sim(a, b) = 1 - levenshtein(a, b) / max(len(a), len(b))

### 4.5 重复检测的第二通道：包络自相关

文本通道单独不够，因为 Whisper 倾向于去重：同一段话说两遍，它可能只输出一遍。所以补一条不依赖语言的信号：

- 同一个说话岛内部，对包络做自相关，找 lag L 使 corr(e[:n-L], e[L:]) 最高，大于等于 0.86 判定后半段是重说。
- 相邻两个岛，直接比较两段包络的相关系数，大于等于 0.88 判定整段重复。

两个关键细节。第一，包络峰值位置有零点几秒误差，必须吸附到最近的词起点（容差 0.30 s），否则剪在词中间会吃掉干净内容。第二，只有文本相似度大于等于 0.55（或该岛没有识别到任何词但包络相关大于等于 0.95）才允许自动剪，否则降为「建议剪」。实测中漏剪的几例正是「只有包络能看出重复、文字里没有重复」的情况，这类归入 suggest 是正确的保守选择。

### 4.6 杂音靠平坦度和过零率

咳嗽、键盘、蜂鸣、外放音乐这些没有文字识别，只能从纹理判断。普通话语音的谱平坦度 p99 约 0.55；咳嗽、键盘、杂音 0.8 以上；纯音提示音过零率高且稳定。

    平坦度 >= 0.70                                    -> 噪声样，auto
    过零率 >= 0.18 且平坦度中等，过零率标准差 <= 0.06  -> 蜂鸣/纯音，auto
    纹理像语音但没有识别到文字                         -> suggest

区间用 100 ms 滑窗平滑，并允许向两侧最多扩展 0.15 秒（条件是能量和纹理仍然符合）。谱平坦度用 exp(mean(log|X|)) / mean|X|，16 ms 窗口、10 ms 步长，向量化用 sliding_window_view，别写逐帧循环：

    sw = np.lib.stride_tricks.sliding_window_view(y, win)[::hop]
    mag = np.abs(np.fft.rfft(sw, axis=1))[:, 1:]
    flat = np.exp(np.mean(np.log(np.maximum(mag, 1e-9)), axis=1)) / np.mean(mag, axis=1)
    zcr = np.sum(np.abs(np.diff(np.sign(sw), axis=1)) > 0, axis=1) / float(win)

### 4.7 边界精修和合并：两个容易出错的地方

精修：非静音类型的剪辑点，吸附到相邻的短静音段（间隔小于等于 0.15 s，静音长度小于等于 0.30 s），避免剪在词中间；但不跨过过长静音。

合并必须只合并同一 tier 的相邻区间。早期版本把 auto 和 suggest 一起合并，结果是相邻的干净句子被 auto 顺带剪掉。这是实测中误剪的主要来源之一。

保留片段算出来之后还有一步：两段选中剪辑之间保留内容不足 0.20 秒时，把两段合并。否则渲染会产生极短碎片，ffmpeg 的 concat 会带来时长漂移。

### 4.8 渲染

保留片段用一条 filter graph 完成，每个拼接处加 12 ms 淡入淡出，否则剪切点有爆音：

    [0:v]trim=start=s:end=e,setpts=PTS-STARTPTS[v0]
    [0:a]atrim=start=s:end=e,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.012,afade=t=out:st=D-0.012:d=0.012[a0]
    [v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]

如果最终没有剪任何内容，走 -c copy 直接复制，秒出成片。检测到 h264_nvenc 可用时用 GPU 编码，否则 libx264 的 crf 21。检测方法是跑一次 1 秒 testsrc 到 null 输出，结果缓存。

## 5. 怎么证明「准确率高」

没有标注就只能凭感觉调参，而且改一个阈值会悄悄破坏另一条规则。做法：用 ffmpeg 合成带标注的口播测试视频（正常句子，加上故意插入的停顿、整句重复、改口、口癖、杂音），标注存成 *_truth.json，每条 unit 带 bad 标记、targets（该剪的区间）和 target_len。

两个指标：

    HIT = 标注区间被剪辑点覆盖大于等于 0.80
    FP  = 干净 unit 被剪掉大于 10% 的说话内容

评测脚本用缓存的 ASR 结果（--cache），所以改规则不需要重新跑识别，迭代一次几秒。循环是固定的：改规则，跑评测，看 HIT 和 FP，只调其中一项。把误剪次数写进日志，比看「剪了多少秒」有意义得多。

实测（4 段：22 s / 51 s / 79 s / 152 s 拼接长视频）：

| 测试 | 该剪点 | 召回 | 误剪干净片段 |
|---|---|---|---|
| 22 s | 6 | 6/6 | 0 |
| 51 s | 13 | 10/13 | 0 |
| 79 s | 20 | 19/20 | 1 |
| 152 s 拼接 | 39 | 33/37（去掉拼接造成的 2 个尾部标记） | 0 |
| 合计 | 78 | 68（87%） | 1/62 |

调参原则：先保证零误剪，再提高召回。任何阈值放宽都要同时看 FP 次数。

## 6. 打包成 exe

### 6.1 命令

    python -m PyInstaller --onefile --windowed --name RoughCut --collect-all ctranslate2 --collect-all faster_whisper --collect-all tokenizers --exclude-module torch --exclude-module scipy --exclude-module pandas --exclude-module matplotlib gui.py

产物在 dist/RoughCut.exe（154 MB），改名成 口播粗剪.exe 放进发布目录。注意 PyInstaller 的输出目录参数是 --distpath，不是 -o。

--collect-all 是必需的：ctranslate2 带 .dll，tokenizers 和 faster_whisper 带数据文件，PyInstaller 的默认导入分析抓不全，不收集会在运行时报「找不到 xxx.dll」。排除 torch、scipy、pandas、matplotlib 能省下几百 MB，这些模块只是被可选 import 牵连进来。

### 6.2 模型不能内嵌

faster-whisper-large-v3 的 model.bin 是 3 GB，塞进 exe 不可行。策略是 exe 同目录放 models/faster-whisper-large-v3/，找不到则首次运行自动下载，镜像顺序 ModelScope 优先、hf-mirror 其次（国内访问 HuggingFace 经常不通）。

查找顺序必须显式写清楚，不能依赖 __file__：

    环境变量 ROUGHCUT_MODEL_DIR
      -> exe 同目录 models/     (冻结时用 sys.executable 的目录)
      -> 当前工作目录 models/
      -> %APPDATA%\roughcut\models

判断模型是否就绪要检查四个文件存在且大小大于 100 字节：config.json、model.bin、tokenizer.json、preprocessor_config.json。只检查目录存在会误判，因为下载中断留下的 .part 文件看起来像完整目录。写入前先试探目录可写（写一个 .rc_write_test 再删）。

ffmpeg 同理：环境变量，exe 同目录，打包内嵌（sys._MEIPASS），PATH。发布目录自带 ffmpeg.exe 和 ffprobe.exe，避免用户没装。

### 6.3 --windowed 没有控制台

sys.stdout 是 None，任何 print 都会崩。把 stdout 和 stderr 换成自定义 TextIOBase 子类，写入界面日志区，同时写一份日志文件：

    class _Stream(io.TextIOBase):
        def write(self, s):
            if s:
                self.gui.events.put(("log", s))
                if self.gui.logfile:
                    self.gui.logfile.write(s)
                    self.gui.logfile.flush()
            return len(s)

    sys.stdout = self._Stream(self)
    sys.stderr = self._Stream(self)

带参数运行时走 CLI 分支并重定向到 roughcut_log.txt。这一点很关键：打包后仍然可以用命令行跑一次来验证，比只看窗口能否打开有说服力。

### 6.4 界面不能阻塞

分析在 daemon 线程里跑，结果通过 queue.Queue 传回主线程，主线程用 root.after(250, poll) 消费事件。Tkinter 不是线程安全的，子线程直接操作控件会出问题。

### 6.5 发布目录

    口播粗剪.exe                     154 MB
    ffmpeg.exe / ffprobe.exe         自带
    models/faster-whisper-large-v3/  3.1 GB
    使用说明.txt
    开发教程.md
    roughcut_work/                   运行时自动创建：缓存、字幕、剪辑清单、日志

### 6.6 验证打包是否成功

最小测试：带参数运行一次 CLI，检查日志里的剪辑清单和输出 MP4 的时长。这一步能确认 ctranslate2、numpy、模型加载在冻结环境里都正常。实际验证结果：78.7 秒的输入成片 42.2 秒，模型已就绪不需要下载。

## 7. 需要注意的问题

按代价从高到低。

1. condition_on_previous_text 默认 True，长音频里会陷入重复幻觉循环，把同一句话输出几十次。必须设为 False。这一项对长口播的准确率影响最大，而且症状隐蔽：不是报错，而是识别文本变长。
2. 词时间戳漂移导致误剪。靠能量边界吸附解决，不能信任 ASR 时间。
3. 合并不同 tier 的区间导致误剪。见 4.7。
4. 整句重复和词级重复同时命中同一区域，两处都被剪。见 4.4。
5. VAD 用不用要看场景。开启 faster-whisper 的 VAD 会把停顿切掉，反而削弱停顿检测。默认关闭，用自算的能量时间轴。
6. 剪超过 45% 是危险信号。程序在剪掉比例超过 45% 时提示人工复核，这条能拦住大多数规则失控。
7. 中文路径和 GBK 控制台。跑脚本前设 PYTHONUTF8=1，文件一律显式 encoding="utf-8"。
8. 模型下载失败。镜像顺序要试两个，并给出手动放置模型目录的说明，否则用户卡在第一步。
9. onefile 每次启动要解压到临时目录，冷启动几秒。如果嫌慢，改用 --onedir 发布整个目录。
10. 未签名的 150 MB 单文件 exe 会被 SmartScreen 和杀毒软件拦。个人使用范围内不签名，要在说明里写清楚「允许运行」。
11. 三次同类失败就停下来。打包、路径、API 这类环境假设错误时，写一个 20 行的 probe 脚本一次性收集实际形态（dir(x)、hasattr），比反复猜快。
12. 改完立刻语法检查：python -c "import ast; ast.parse(open(f, encoding='utf-8').read())"。多模块项目里，一个未闭合的括号会让整个流水线静默失败。

## 8. 参数怎么调

| 参数 | 默认 | 什么时候调 |
|---|---|---|
| pause_threshold | 1.2 s | 语速慢、停顿多可以调到 1.5 |
| pause_keep | 0.5 s | 太小句子衔接突兀，太大成片里留空白 |
| min_edge_silence | 0.25 s | 开头结尾静音小于它不剪，避免吃掉第一个词 |
| filler_mode | strict | strict 只剪嗯/呃；loose 也剪那个/这个；off 不剪 |
| noise_flat | 0.70 | 杂音漏剪就调低，误剪就调高 |
| noise_zcr | 0.18 | 蜂鸣漏剪就调低 |
| max_repeat_len | 14 | 词级重复窗口最长 token 数 |
| max_repeat_gap | 3.0 s | 超过不算重复 |
| restart_min_chars | 6 | 重起句的最小共同前缀 |
| halluc_ratio | 0.22 | 幻觉词判据，调高更激进 |
| envelope_repeat | True | 关掉只用文字重复 |
| vad | False | 一般不要开 |

改规则不需要重新理解整个项目：改 rc_rules.py 的某条规则，跑 tests/eval_offline.py，看 HIT 和 FP，重新打包。

## 9. 从零复现的步骤

1. 建目录，装依赖（第 0 节）。
2. 先写 rc_paths.py：冻结与非冻结的路径判断，模型和 ffmpeg 的查找顺序。后面的每个模块都依赖它。
3. 写 rc_audio.py 和 rc_timeline.py，用一段真实口播验证：打印说话岛列表和每岛文字，肉眼检查边界对不对。这一步不需要规则。
4. 接 rc_asr.py，确认 device_used 和 compute_type，确认逐词时间戳存在。
5. 实现规则，先只开停顿和整句重复，跑一段真实视频看清单；然后逐条加规则，每加一条都跑评测。
6. 写 rc_render.py，先跑 -c copy 分支确认无剪辑时输出正确，再跑 trim/concat 分支。
7. 写标注测试视频和评测脚本，记录 HIT 和 FP。
8. 写 GUI，分析和渲染走线程加 queue。
9. 打包，用 CLI 模式验证，再用 GUI 验证。
10. 发布：在 Release 中提供自行构建的 exe 和说明；模型、FFmpeg 与 KeSpeech 派生数据不随仓库或 Release 分发。

## 10. 当前局限与扩展方向

语义层面的「说错内容」（内容讲错、没有语言标记）无法自动判断，现在只能靠改口标记和重复检测。要扩展，把逐句字幕送 LLM 复核，输出区间建议，仍然走同一 tier 机制，架构不用改。

其他方向：导出剪辑决策文件（Premiere EDL 或 DaVinci FCP XML），用户在专业软件里微调；把 Treeview 换成带波形的时间轴，剪辑点可视化更直观；剪接处补一段环境底噪，消除「真空感」；用 large-v3-turbo 或 ONNX 导出提速，识别缓存已经让同一视频二次分析降到零点几秒。
