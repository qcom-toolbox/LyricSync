# LyricSync

Make synced `.lrc` lyrics for any song, entirely on your own GPU. Nothing is uploaded anywhere.

LyricSync isolates the vocals, transcribes them with Whisper, and splits the words into lyric lines with timestamps. It's tuned to handle heavily autotuned vocals. It runs as a small web app in your browser.

## Features

- **Transcribe:** get lyrics and timing straight from the audio.
- **Align my lyrics:** paste lyrics you already have (plain text or an existing `.lrc`) and get exact text with accurate timing.
- **Vocal isolation** with BS-RoFormer before transcription, which cuts down on errors and made-up lines.
- **Enhanced LRC** (optional): word-by-word timestamps.
- **Karaoke preview:** play the song in the app and watch the lyrics highlight. Click any line to jump there.
- **Batch mode:** writes a `song.lrc` next to every audio file in a folder.
- Reads mp3, wav, flac, m4a, ogg, opus, aac, wma, webm and mp4.

## Requirements

|                | Minimum | Recommended |
|----------------|---------|-------------|
| **GPU**        | NVIDIA RTX 20-series / GTX 16-series (Turing) or newer, **8 GB VRAM** | RTX 30-series or newer, 12 GB+ VRAM |
| **GPU driver** | NVIDIA 570 or newer (CUDA 12.8) | Latest driver |
| **RAM**        | 8 GB | 16 GB |
| **Disk**       | 12 GB free | 20 GB free (if you try several Whisper models) |
| **OS**         | Linux x86-64 or Windows 10/11 64-bit | |

(macOS on Apple Silicon also works, see [macOS](#macos) below.)
| **Software**   | Python 3.12, [ffmpeg](https://ffmpeg.org/) on your `PATH` | [uv](https://docs.astral.sh/uv/) for faster setup |

You'll also need an internet connection the first time, to download the packages and models.

**Not supported:** AMD and Intel GPUs, Intel Macs, running without a GPU on Linux/Windows (CPU only), and NVIDIA cards older than Turing (GTX 10-series and earlier). The CUDA 12.8 build of PyTorch used here doesn't support those.

### Where these numbers come from

Measured on a 1m46s song with vocal isolation on:

| Part | VRAM | Disk |
|------|------|------|
| Vocal isolation (BS-RoFormer) | ~3.2 GB | 0.6 GB |
| + Whisper `large-v3` | ~5.8 GB peak in total | 3 GB |
| + Whisper `large-v3-turbo` instead | ~6.7 GB peak in total | 1.6 GB |
| Python packages (PyTorch, CUDA libs, etc.) | n/a | ~7.6 GB |

Peak RAM use was about 5.4 GB.

## Quick start

### Linux

```bash
git clone https://github.com/qcom-toolbox/LyricSync.git
cd LyricSync
./run.sh
```

The first run sets everything up by itself and downloads a few GB of packages. After that, `./run.sh` just starts the app and opens it in your browser at <http://127.0.0.1:7860>. If [uv](https://docs.astral.sh/uv/) is installed, setup uses it and goes much faster.

To add LyricSync to your app menu:

```bash
cat > ~/.local/share/applications/lyricsync.desktop <<EOF
[Desktop Entry]
Type=Application
Name=LyricSync
Exec=$PWD/run.sh
Path=$PWD
Terminal=true
Icon=audio-x-generic
Categories=AudioVideo;Audio;
EOF
```

### macOS (Apple Silicon)

Needs an M1 or newer Mac (16 GB RAM recommended), Python 3.12 and ffmpeg, e.g. `brew install python@3.12 ffmpeg uv`. Then:

```bash
git clone https://github.com/qcom-toolbox/LyricSync.git
cd LyricSync
./run.sh
```

It's much slower than on an NVIDIA GPU. Vocal isolation runs on the Mac's GPU (MPS) and takes about 3 to 5 times the song's length on an M4 MacBook Air, more as the chip heats up. Whisper runs on the CPU (CTranslate2 has no Mac GPU support), so the default model there is `large-v3-turbo`. To get lyrics faster, turn off vocal isolation, which can cost some accuracy.

### Windows

```bat
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Then double-click `LyricSync.bat`.

The vocal-isolation model (~600 MB) and the Whisper model (~3 GB) download automatically the first time you use them.

## Tips

- **Set the language.** Autotune often fools auto-detect.
- Use the **Context hint** for artist names and slang so Whisper spells them right.
- If the lines are a little early or late everywhere, fix it with **Global offset**.
- If you already know the lyrics, **Align** mode gives the best results.

## Output

When you process a single song, the `.lrc` file is saved to `output/`, and you can also download it from the app. In batch mode, each `.lrc` is saved next to its audio file.

## Built with

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) ·
[stable-ts](https://github.com/jianfch/stable-ts) ·
[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) ·
[Gradio](https://www.gradio.app/) ·
[PyTorch](https://pytorch.org/)

## License

Copyright (C) 2026 Enzo Quirici

LyricSync is free software, released under the [GNU General Public License v3.0](LICENSE) or (at your option) any later version.
