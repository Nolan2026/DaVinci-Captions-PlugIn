from __future__ import annotations

"""
main.py
───────
Pipeline orchestrator for the Auto Captions tool.

Can be used in two ways:

  CLI (verification / headless):
    python main.py --input video.mp4 --language auto --backend faster-whisper

  As a library (called from ui.py):
    from main import run_pipeline
    results = run_pipeline(video_path, language, backend, preset,
                           target_track, output_dir, progress_cb)
"""

import sys

# Force UTF-8 output on Windows (handles Telugu/Hindi/box-drawing chars)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import logging
import time
from pathlib import Path
from typing import Callable, Optional

# ─── Local modules ────────────────────────────────────────────────────────────
from audio_extractor import extract_audio, UnsupportedAudioError, FFmpegNotFoundError
from asr_engine import create_backend, list_backends, WordToken
from segmenter import segment_words, print_chunks
from style_engine import build_styled_chunks, list_presets
from resolve_bridge import export_all

# ─── Logging setup ────────────────────────────────────────────────────────────

def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


logger = logging.getLogger(__name__)


# ─── Pipeline ─────────────────────────────────────────────────────────────────

class PipelineResult:
    """Holds the outputs of a successful pipeline run."""
    def __init__(
        self,
        word_count:   int,
        chunk_count:  int,
        duration:     float,
        script_path:  str,
        srt_path:     str,
        ass_path:     str,
        scripts_dir:  str,
        elapsed:      float,
    ):
        self.word_count  = word_count
        self.chunk_count = chunk_count
        self.duration    = duration
        self.script_path = script_path
        self.srt_path    = srt_path
        self.ass_path    = ass_path
        self.scripts_dir = scripts_dir
        self.elapsed     = elapsed


def run_pipeline(
    video_path:    str,
    language:      str = "auto",
    backend_name:  str = "faster-whisper",
    preset_name:   str = "CapTik Bold",
    target_track:  int = 2,
    output_dir:    Optional[str] = None,
    fps:           float = 25.0,
    max_words:     int = 5,
    pause_threshold: float = 0.5,
    progress_cb:   Optional[Callable[[float, str], None]] = None,
    verbose:       bool = False,
) -> PipelineResult:
    """
    Execute the full Auto Captions pipeline end-to-end.

    Stages:
      1. Extract 16 kHz mono WAV from the input video/audio.
      2. Transcribe with the selected ASR backend.
      3. Segment words into caption chunks.
      4. Apply style and build keyframe data.
      5. Generate Resolve inject script + SRT + ASS files.

    Args:
        video_path:      Path to the source video or audio file.
        language:        Language code: ``'en'``, ``'te'``, ``'hi'``, ``'auto'``.
        backend_name:    ASR backend: ``'faster-whisper'`` or ``'bhashini'``.
        preset_name:     Style preset: ``'CapTik Bold'``, ``'Neon Pop'``,
                         ``'Minimal'``.
        target_track:    Resolve video track index for caption clips (default 2).
        output_dir:      Where to save SRT / ASS files.
                         Defaults to the same folder as the input video.
        fps:             Timeline FPS for keyframe generation (default 25).
        max_words:       Max words per caption chunk (default 5).
        pause_threshold: Inter-word pause that triggers a chunk split (default 0.5 s).
        progress_cb:     Optional callback ``(fraction: float, status: str) → None``
                         called at each pipeline stage (0.0 – 1.0).
        verbose:         Enable debug-level logging.

    Returns:
        :class:`PipelineResult` with all output paths and statistics.

    Raises:
        FileNotFoundError:     Input file not found.
        UnsupportedAudioError: File has no audio or unsupported format.
        FFmpegNotFoundError:   ffmpeg not installed.
        EnvironmentError:      Bhashini credentials missing (if using Bhashini).
        RuntimeError:          ASR failed to produce any words.
    """
    if verbose:
        _configure_logging(verbose=True)

    t_start = time.monotonic()

    def _progress(frac: float, msg: str) -> None:
        logger.info("[%.0f%%] %s", frac * 100, msg)
        if progress_cb:
            progress_cb(frac, msg)

    # ── Stage 1: Extract audio ─────────────────────────────────────
    _progress(0.05, "Extracting audio with ffmpeg…")
    src = Path(video_path)
    out_dir = output_dir or str(src.parent)
    wav_path = extract_audio(video_path, output_dir=out_dir)

    # ── Stage 2: Transcribe ────────────────────────────────────────
    _progress(0.15, f"Loading ASR backend ({backend_name})…")
    backend = create_backend(backend_name)
    _progress(0.20, f"Transcribing with {backend.display_name}…")
    words: list[WordToken] = backend.transcribe(wav_path, language=language)

    if not words:
        raise RuntimeError(
            "The ASR engine returned no words. "
            "Check that the audio contains speech and the language setting is correct."
        )

    _progress(0.60, f"Transcription complete — {len(words)} words")

    # ── Stage 3: Segment ──────────────────────────────────────────
    _progress(0.65, "Segmenting words into caption chunks…")
    chunks = segment_words(
        words,
        max_words=max_words,
        pause_threshold=pause_threshold,
    )
    audio_duration = words[-1].end if words else 0.0

    # ── Stage 4: Style ────────────────────────────────────────────
    _progress(0.75, f"Building style data (preset: {preset_name})…")
    styled = build_styled_chunks(chunks, preset_name=preset_name, fps=fps)

    # ── Stage 5: Export ───────────────────────────────────────────
    _progress(0.85, "Generating Resolve inject script and subtitle files…")
    paths = export_all(
        styled,
        output_dir=out_dir,
        target_track=target_track,
        script_name="AutoCaptions_Run",
    )

    elapsed = time.monotonic() - t_start
    _progress(1.00, f"Done in {elapsed:.1f}s — {len(chunks)} captions ready")

    return PipelineResult(
        word_count=len(words),
        chunk_count=len(chunks),
        duration=audio_duration,
        elapsed=elapsed,
        **paths,
    )


# ─── CLI entry-point ──────────────────────────────────────────────────────────

def _cli() -> None:
    parser = argparse.ArgumentParser(
        prog="auto-captions",
        description=(
            "Auto Captions Tool — generate animated captions from video/audio\n"
            "and inject them into DaVinci Resolve (free version compatible)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the video or audio file.",
    )
    parser.add_argument(
        "--language", "-l", default="auto",
        choices=["auto", "en", "hi", "te"],
        help="Language of the audio (default: auto).",
    )
    parser.add_argument(
        "--backend", "-b", default="faster-whisper",
        choices=list_backends(),
        help="ASR backend to use (default: faster-whisper).",
    )
    parser.add_argument(
        "--preset", "-p", default="CapTik Bold",
        choices=list_presets(),
        help="Caption style preset (default: 'CapTik Bold').",
    )
    parser.add_argument(
        "--track", "-t", type=int, default=2,
        help="Resolve video track index for captions (default: 2).",
    )
    parser.add_argument(
        "--output-dir", "-o", default=None,
        help="Directory for SRT / ASS / inject script (default: same as input).",
    )
    parser.add_argument(
        "--fps", type=float, default=25.0,
        help="Timeline FPS for keyframe generation (default: 25).",
    )
    parser.add_argument(
        "--max-words", type=int, default=5,
        help="Maximum words per caption chunk (default: 5).",
    )
    parser.add_argument(
        "--pause", type=float, default=0.5,
        help="Pause threshold in seconds for chunk splitting (default: 0.5).",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose debug logging.",
    )

    args = parser.parse_args()
    _configure_logging(verbose=args.verbose)

    print("\n" + "═" * 60)
    print("  Auto Captions Tool")
    print("═" * 60)
    print(f"  Input    : {args.input}")
    print(f"  Language : {args.language}")
    print(f"  Backend  : {args.backend}")
    print(f"  Preset   : {args.preset}")
    print(f"  Track    : {args.track}")
    print("═" * 60 + "\n")

    try:
        result = run_pipeline(
            video_path=args.input,
            language=args.language,
            backend_name=args.backend,
            preset_name=args.preset,
            target_track=args.track,
            output_dir=args.output_dir,
            fps=args.fps,
            max_words=args.max_words,
            pause_threshold=args.pause,
            verbose=args.verbose,
        )
    except (FileNotFoundError, UnsupportedAudioError, FFmpegNotFoundError,
            EnvironmentError, RuntimeError) as exc:
        print(f"\n❌  ERROR: {exc}\n")
        sys.exit(1)

    print("\n" + "═" * 60)
    print(f"  ✅  Pipeline complete in {result.elapsed:.1f}s")
    print("═" * 60)
    print(f"  Words transcribed : {result.word_count}")
    print(f"  Caption chunks    : {result.chunk_count}")
    print(f"  Audio duration    : {result.duration:.1f}s")
    print()
    print("  Output files:")
    print(f"    Resolve script  : {result.script_path}")
    print(f"    SRT subtitle    : {result.srt_path}")
    print(f"    ASS (karaoke)   : {result.ass_path}")
    print()
    print("  ▶  Next step in DaVinci Resolve (free):")
    print(f"       Workspace  →  Scripts  →  AutoCaptions_Run")
    print()
    print("  ▶  Fallback (any Resolve version):")
    print(f"       File  →  Import  →  Subtitles  →  {result.srt_path}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    _cli()
