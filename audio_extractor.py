"""
audio_extractor.py
──────────────────
Extracts and normalizes audio from any video/audio file to a 16 kHz
mono WAV — the exact format required by Whisper models.

Uses ffmpeg via subprocess (robust cross-platform).
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Supported input formats ──────────────────────────────────────────────────
SUPPORTED_VIDEO = {
    ".mp4", ".mkv", ".mov", ".avi", ".wmv", ".flv",
    ".webm", ".m4v", ".ts", ".mts", ".m2ts", ".3gp",
}
SUPPORTED_AUDIO = {
    ".mp3", ".wav", ".aac", ".m4a", ".ogg", ".flac",
    ".opus", ".wma", ".aiff", ".aif",
}
SUPPORTED_ALL = SUPPORTED_VIDEO | SUPPORTED_AUDIO


# ─── Exceptions ───────────────────────────────────────────────────────────────

class FFmpegNotFoundError(RuntimeError):
    """Raised when ffmpeg is not installed or not on PATH."""


class UnsupportedAudioError(ValueError):
    """Raised when the input file format is not supported or has no audio."""


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _verify_ffmpeg() -> None:
    """Check that ffmpeg is accessible. Raises FFmpegNotFoundError if not."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise FFmpegNotFoundError("ffmpeg returned a non-zero exit code.")
    except FileNotFoundError:
        raise FFmpegNotFoundError(
            "ffmpeg not found on PATH.\n"
            "  Windows: download from https://ffmpeg.org/download.html\n"
            "           then add the 'bin/' folder to your system PATH.\n"
            "  Or via winget: winget install Gyan.FFmpeg"
        )


# ─── Public API ───────────────────────────────────────────────────────────────

def extract_audio(
    input_path: str,
    output_dir: Optional[str] = None,
) -> str:
    """
    Extract audio from *input_path* and save it as a 16 kHz mono WAV.

    Args:
        input_path:  Path to the source video or audio file.
        output_dir:  Directory for the output WAV.
                     Defaults to the system temp directory.

    Returns:
        Absolute path to the extracted ``<stem>_audio_16k.wav`` file.

    Raises:
        FileNotFoundError:     Source file does not exist.
        UnsupportedAudioError: File extension not supported, or ffmpeg
                               produced an empty / missing output.
        FFmpegNotFoundError:   ffmpeg not installed.
    """
    _verify_ffmpeg()

    src = Path(input_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")

    ext = src.suffix.lower()
    if ext not in SUPPORTED_ALL:
        raise UnsupportedAudioError(
            f"Unsupported file extension '{ext}'.\n"
            f"Supported formats: {sorted(SUPPORTED_ALL)}"
        )

    out_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{src.stem}_audio_16k.wav"

    logger.info("Extracting audio: '%s' → '%s'", src.name, dest)

    cmd = [
        "ffmpeg", "-y",          # overwrite output without asking
        "-i", str(src),          # input file
        "-vn",                   # drop video stream
        "-acodec", "pcm_s16le",  # PCM 16-bit signed little-endian
        "-ar", "16000",          # 16 000 Hz sample rate (Whisper native)
        "-ac", "1",              # downmix to mono
        "-loglevel", "error",    # suppress verbose ffmpeg output
        str(dest),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,         # allow up to 10 min for large files
        )
    except subprocess.TimeoutExpired:
        raise UnsupportedAudioError("ffmpeg timed out after 10 minutes.")

    if result.returncode != 0:
        raise UnsupportedAudioError(
            f"ffmpeg failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )

    if not dest.exists() or dest.stat().st_size == 0:
        raise UnsupportedAudioError(
            "ffmpeg produced an empty output file. "
            "The source may have no audio track, or the format is corrupt."
        )

    size_mb = dest.stat().st_size / (1024 * 1024)
    logger.info("Audio extracted successfully (%.2f MB): %s", size_mb, dest)
    return str(dest)


def get_duration(wav_path: str) -> float:
    """
    Return the duration in seconds of a WAV file.

    Tries soundfile first (fast, no subprocess); falls back to ffprobe;
    last resort: estimates from file size for 16 kHz / 16-bit / mono WAV.
    """
    # Method 1: soundfile
    try:
        import soundfile as sf  # type: ignore
        with sf.SoundFile(wav_path) as f:
            return len(f) / f.samplerate
    except Exception:
        pass

    # Method 2: ffprobe
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                wav_path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception:
        pass

    # Method 3: file-size heuristic (16 kHz, 16-bit, mono → 32 000 B/s)
    return os.path.getsize(wav_path) / 32_000


def supported_extensions() -> set:
    """Return the full set of supported file extensions (with leading dot)."""
    return SUPPORTED_ALL.copy()
