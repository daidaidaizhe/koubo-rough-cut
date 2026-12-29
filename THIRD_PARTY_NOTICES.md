# Third-party notices

This repository intentionally does not redistribute large binaries datasets, which are fetched or supplied separately by the user.

## faster-whisper and Whisper models

The application depends on the `faster-whisper` Python package and can download `Systran/faster-whisper-large-v3` and related converted models from ModelScope or Hugging Face mirrors.

- faster-whisper: <https://github.com/SYSTRAN/faster-whisper>
- Model family: <https://huggingface.co/Systran/faster-whisper-large-v3>

The Python package and model have their own licenses and notices. This repository does not bundle either of them.

## FFmpeg and FFprobe

The application invokes a separately installed FFmpeg and FFprobe. This repository and its GitHub Releases do not include those binaries.

- FFmpeg project and license information: <https://ffmpeg.org/legal.html>
- Recommended Windows builds: <https://www.gyan.dev/ffmpeg/builds/>

Users who redistribute FFmpeg binaries must comply with the license of the exact build and its enabled libraries.

## KeSpeech-derived test data

The original development benchmark used clips from KeSpeech to construct synthetic rough-cut videos. Those videos and their derived annotations are not included in this repository.

The KeSpeech dataset license prohibits non-commercial use, adaptations, and redistribution of the dataset to third parties. See [docs/DATASETS.md](docs/DATASETS.md) for details.

- Dataset information: <https://github.com/tzyll/KeSpeech>
- License: <https://github.com/tzyll/KeSpeech/blob/main/dataset_license.md>
