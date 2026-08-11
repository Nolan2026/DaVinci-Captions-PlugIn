# Auto Captions Tool 🎬

Auto-generate **animated, word-highlighted captions** (CapCut / TikTok style)
from any video or audio file, and inject them directly into
**DaVinci Resolve (free version)** — using only free, open-source components.

---

## Features

| Feature | Detail |
|---|---|
| **Local ASR** | `faster-whisper` — word-level timestamps, GPU or CPU |
| **Indian Languages** | Bhashini Dhruva REST API (Telugu, Hindi) — no model download |
| **Auto model selection** | GPU → `large-v3` · CPU → `medium` |
| **Caption chunks** | 2–5 words, split on natural pauses > 0.5 s |
| **Style presets** | CapTik Bold · Neon Pop · Minimal |
| **Resolve (free)** | Injects via Script Menu — no Studio licence needed |
| **Subtitle fallback** | `.srt` + `.ass` (karaoke timing) always exported |
| **Desktop UI** | Dark Tkinter app with live log and progress |

---

## Prerequisites

### 1. Python 3.10+

Download from [python.org](https://www.python.org/downloads/).  
Make sure **"Add Python to PATH"** is checked during install.

### 2. ffmpeg

```powershell
# Option A — winget (recommended)
winget install Gyan.FFmpeg

# Option B — manual
# Download from https://ffmpeg.org/download.html
# Extract and add the bin/ folder to your system PATH
```

Verify: `ffmpeg -version`

### 3. DaVinci Resolve

Download and install the **free version** from  
[blackmagicdesign.com/products/davinciresolve](https://www.blackmagicdesign.com/products/davinciresolve)

> **No Studio licence required.** The tool uses the officially supported
> Script Menu injection pattern available in the free version.

---

## Installation

```powershell
cd "d:\~Projects codes\Auto Captions\caption-tool"

# Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### GPU support (optional but strongly recommended)

If you have an NVIDIA GPU, install the matching CUDA-enabled PyTorch:

```powershell
# Example for CUDA 12.1 — check your CUDA version with: nvcc --version
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

The tool auto-detects CUDA on launch and selects the best model size.

---

## Bhashini API Setup (Telugu / Hindi only)

> Skip this if you only use English with `faster-whisper`.

1. Go to [bhashini.gov.in](https://bhashini.gov.in/) and create a **free account**.
2. In your profile, click **"Generate API Key"** and copy the three values.
3. In the `caption-tool/` directory:

```powershell
copy .env.example .env
# Then open .env and fill in:
#   BHASHINI_USER_ID=...
#   BHASHINI_ULCA_KEY=...
#   BHASHINI_INFERENCE_KEY=...
```

---

## DaVinci Resolve — Script Menu Setup

No environment variables are needed for the free version. The tool automatically
deploys its inject script to:

```
%AppData%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Utility\
```

After running the tool, open Resolve and run:

```
Workspace → Scripts → AutoCaptions_Run
```

> **Studio users:** If you have DaVinci Resolve Studio and want external
> scripting instead, set these environment variables in Windows System Settings:
>
> | Variable | Value |
> |---|---|
> | `RESOLVE_SCRIPT_API` | `%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting` |
> | `RESOLVE_SCRIPT_LIB` | `C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll` |
> | `PYTHONPATH` | `%PYTHONPATH%;%RESOLVE_SCRIPT_API%\Modules` |

---

## Usage

### Desktop UI

```powershell
python ui.py
```

1. Click **Browse…** and select your video file.
2. Choose language, backend, and style preset.
3. Click **▶ Generate Captions**.
4. Watch the live log — word timestamps stream in real time.
5. When done, follow the **Next Steps** shown in the Results panel.

### Command-line (verification / headless)

```powershell
# Test ASR pipeline — prints word-timed transcript to console
python main.py --input "sample.mp4" --language auto --backend faster-whisper

# Telugu with Bhashini API
python main.py --input "video.mp4" --language te --backend bhashini

# Full options
python main.py --help
```

---

## Project Structure

```
caption-tool/
│
├── audio_extractor.py   # Extract 16 kHz mono WAV from any video/audio
├── asr_engine.py        # Pluggable ASR: FasterWhisperBackend + BhashiniBackend
├── segmenter.py         # Group word tokens into 2-5 word caption chunks
├── style_engine.py      # Style presets + per-word keyframe data
├── resolve_bridge.py    # Generate inject script + SRT + ASS exports
├── main.py              # Pipeline orchestrator + CLI
├── ui.py                # Tkinter desktop UI
│
├── requirements.txt
├── .env.example         # Copy to .env and fill in Bhashini credentials
└── README.md
```

---

## Adding a Custom Style Preset

Open `style_engine.py` and add a new entry to the `PRESETS` dict:

```python
PRESETS["My Style"] = StylePreset(
    name="My Style",
    font_face="Bebas Neue",
    font_size=0.11,
    font_bold=True,
    color_idle=(0.9, 0.9, 0.9),
    color_active=(1.0, 0.4, 0.1),   # orange highlight
    scale_active=1.20,
    v_anchor=0.80,
)
```

It will appear in both the CLI (`--preset "My Style"`) and the UI dropdown.

---

## Adding a Custom ASR Backend

Create a subclass of `ASRBackend` in `asr_engine.py`:

```python
class MyCustomBackend(ASRBackend):
    def transcribe(self, audio_path: str, language: str = "auto") -> List[WordToken]:
        # your inference code here
        return [WordToken(word="hello", start=0.0, end=0.5)]

    @property
    def display_name(self) -> str:
        return "My Custom Backend"

# Register it:
_BACKEND_REGISTRY["my-backend"] = MyCustomBackend
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ffmpeg not found` | Install ffmpeg and add `bin/` to PATH |
| `No CUDA GPU` | Normal — tool falls back to CPU/medium automatically |
| `Bhashini credentials missing` | Copy `.env.example` → `.env` and fill in values |
| Script not in Resolve menu | Check the scripts folder path in `resolve_bridge.py` |
| Empty transcript | Check language setting; verify audio has speech |
| Resolve says "no timeline" | Open a timeline before running the script |

---

## Subtitle Fallback

If the Resolve inject script doesn't work, import the subtitle files manually:

- **`.srt`** — `File → Import → Subtitles` in Resolve
- **`.ass`** — drag into the timeline; supports karaoke word-highlight styling in compatible players (VLC, mpv)

Both files are saved in the same folder as your video automatically.

---

## License

MIT — free for personal and commercial use.
