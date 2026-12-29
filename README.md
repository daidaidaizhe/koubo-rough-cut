# 口播粗剪（Koubo Rough Cut）

一个面向中文普通话口播视频的本地自动粗剪工具。它会找出停顿、口癖、重复、改口、重起句和明显杂音，先给出可复核的剪辑清单，再由 FFmpeg 输出粗剪后的 MP4。

项目只处理时间轴上的删除，不负责字幕、转场、调色、配乐或画面美化。音频和视频默认全部在本机处理，不会上传到云端。

## 下载使用（Windows）

1. 从 [Releases](https://github.com/daidaidaizhe/koubo-rough-cut/releases/latest) 下载 `KouboRoughCut-Windows-x64.zip` 并解压。
2. 安装 FFmpeg。推荐在终端运行：

   ```powershell
   winget install --id Gyan.FFmpeg -e --source winget
   ```

   也可以自行下载 FFmpeg，把 `ffmpeg.exe` 和 `ffprobe.exe` 放到 `口播粗剪.exe` 同目录。
3. 双击 `口播粗剪.exe`。首次分析时会自动下载 `faster-whisper-large-v3` 模型（约 3.1 GB），之后可离线使用。
4. 选择视频并点击“开始分析”。绿色项目默认自动剪，黄色项目默认不剪；双击列表行可以修改选择。
5. 检查无误后点击“渲染 MP4”。

程序目前没有代码签名。Windows SmartScreen 或杀毒软件可能提示未识别发布者，请核对 Release 中公布的 SHA-256 后自行决定是否运行。

## 功能

- 删除过长停顿以及开头、结尾静音
- 删除明显的“嗯、呃、额、唔”等口癖
- 识别整句重复、短语重复和包络相似的整段重说
- 删除“不对、说错了、应该是”等改口标记之前的内容
- 识别说到一半重新开始的句子
- 检测说话中间的咳嗽、蜂鸣、静电等异常音段
- 提供本地浏览器审阅界面，可逐条勾选和试听
- 缓存语音识别结果，同一视频再次分析时无需重复识别

## 命令行使用

### 从源码运行

需要 Python 3.10–3.12、FFmpeg，以及可用的 Tk（仅图形界面需要）。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python roughcut.py --help
```

macOS / Linux 还需要让 `ffmpeg` 和 `ffprobe` 出现在 `PATH` 中。GUI 的“打开文件”和“试听”操作目前主要针对 Windows 设计，其他平台建议先使用命令行。

### 常用命令

```bash
python roughcut.py 我的口播.mp4
python roughcut.py 我的口播.mp4 --mode report
python roughcut.py 我的口播.mp4 --review
python roughcut.py 我的口播.mp4 -o 成片.mp4 --mode all
```

- `--mode report`：只输出分析结果和剪辑清单，不渲染。
- `--review`：打开 `http://127.0.0.1:8000`，逐条确认后再渲染。
- `--mode all`：把“建议剪”的中等置信度项目也剪掉。
- `--fillers strict|loose|off`：控制口癖处理强度。
- `--pause-threshold`、`--pause-keep`：控制停顿阈值和保留时长。
- `--noise on|off`：控制杂音检测。

运行结果会写入输入视频旁的 `*_粗剪_work` 目录，包括逐句字幕、剪辑清单、识别缓存和渲染日志。

## 模型与隐私

程序按以下顺序查找模型：

1. 环境变量 `ROUGHCUT_MODEL_DIR`
2. 可执行文件同目录的 `models/`
3. 当前工作目录的 `models/`
4. `%APPDATA%\roughcut\models`

找不到模型时，程序会从 ModelScope 和 Hugging Face 镜像下载。模型文件不保存在本仓库，也不包含在 Release 中。

视频、音频、字幕和识别缓存均在本地处理。只有首次下载模型时会产生网络请求。

## 实测结果

原项目在 4 段带标注中文测试视频（22 秒、51 秒、79 秒和 152 秒拼接视频）上测试：

- 78 个应剪片段命中 68 个，召回率约 87%
- 62 个干净片段误剪 1 个，误剪率约 1.6%
- 剪辑边界典型误差约 ±0.2–0.5 秒
- 纯 CPU、`large-v3` int8 处理 151.8 秒视频，语音识别约 191 秒

这些数字来自开发时的 KeSpeech 派生测试集。由于 KeSpeech 的许可限制，本仓库不附带这些测试视频和标注；生成脚本保留在 `tests/` 中，使用者需要自行取得数据并遵守其许可。

## 已知限制

- 只能判断时间轴层面的停顿、重复、口癖、改口和杂音，无法判断“内容本身讲错了”。
- 自动结果不是最终成片，建议首次使用时检查黄色建议项，或直接用 `--review` 审阅。
- 剪掉超过 45% 的内容时，程序会提示人工复核。
- `large-v3` 模型在纯 CPU 上较慢；有 NVIDIA GPU 时会自动尝试 CUDA。
- 无 NVIDIA GPU 时使用 CPU；渲染时自动检测 `h264_nvenc`，否则使用 `libx264`。

## 开发与测试

完整实现说明见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)。

```bash
python -m unittest discover -s tests -v
python -m compileall .
```

`tests/make_real_test*.py` 用于生成带标注的 KeSpeech 测试视频，需要本地 Parquet 数据文件。`tests/eval_offline.py` 可对已有视频、标注和 ASR 缓存运行离线评测。

## 数据与第三方许可

- 本仓库中的原创源码和文档使用 [MIT License](LICENSE)。
- 仓库不包含 KeSpeech 原始音频、派生视频或标注文件。
- 仓库和 Release 不包含 Whisper 模型、FFmpeg、FFprobe。
- 使用者须自行遵守随后安装的依赖和数据集的许可。

详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [docs/DATASETS.md](docs/DATASETS.md)。
