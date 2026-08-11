"""
resolve_bridge.py
─────────────────
All DaVinci Resolve integration lives here.

Since the **free version** of DaVinci Resolve does not expose external
Python scripting, this module uses the officially supported
**Script Menu injection** pattern:

  1. A self-contained ``AutoCaptions_Run.py`` script is generated with
     all caption data and Resolve API calls pre-baked.
  2. The script is deployed to Resolve's Utility Scripts folder:
       %AppData%\\Blackmagic Design\\DaVinci Resolve\\Support\\
               Fusion\\Scripts\\Utility\\
  3. The user runs it from inside Resolve:
       Workspace  →  Scripts  →  AutoCaptions_Run
     The ``resolve``, ``fusion``, and ``bmd`` globals are auto-injected
     by Resolve at that point, giving full API access.

As a universal fallback (works on both free and Studio, no scripting
needed) the module also generates:
  • An ``.srt`` subtitle file  —  import via File → Import → Subtitles
  • An ``.ass`` subtitle file with karaoke ``{\\k}`` timing tags for
    word-highlight styling (supported by most subtitle renderers)

Design: all public functions are pure (no side-effects on construction)
and can be called from the CLI or the Tkinter UI indifferently.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import List, Optional

from style_engine import StyledChunk, color_to_hex

logger = logging.getLogger(__name__)

# ─── Resolve paths ────────────────────────────────────────────────────────────

def _resolve_scripts_dir() -> Path:
    """
    Return the Resolve Utility Scripts directory for the current user (Windows).

    This is where scripts placed here appear under:
      Workspace → Scripts → (script name)
    """
    appdata = os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")
    return (
        Path(appdata)
        / "Blackmagic Design"
        / "DaVinci Resolve"
        / "Support"
        / "Fusion"
        / "Scripts"
        / "Utility"
    )


# ─── Exceptions ───────────────────────────────────────────────────────────────

class ResolveNotRunningError(RuntimeError):
    """Raised when the generated inject script can't connect to Resolve."""


class NoActiveTimelineError(RuntimeError):
    """Raised when no timeline is open in the active Resolve project."""


# ─── Inject script generator ──────────────────────────────────────────────────

_INJECT_SCRIPT_HEADER = '''\
# ╔══════════════════════════════════════════════════════════╗
# ║          AUTO CAPTIONS TOOL — Resolve Inject Script      ║
# ║   Auto-generated — do NOT edit by hand                   ║
# ║                                                          ║
# ║  HOW TO RUN:                                             ║
# ║    In DaVinci Resolve (free or Studio):                  ║
# ║      Workspace  →  Scripts  →  AutoCaptions_Run          ║
# ╚══════════════════════════════════════════════════════════╝

# This script uses the `resolve` global that Resolve automatically
# injects when a script is run from the Scripts menu.

import sys, os, traceback

'''

_INJECT_SCRIPT_BODY = '''\

def _col(r, g, b):
    """Normalised RGB → Resolve colour dict."""
    return {"R": float(r), "G": float(g), "B": float(b), "A": 1.0}


def _frames(secs, fps):
    return int(float(secs) * float(fps))


def _timecode(secs, fps):
    """Seconds → 'HH:MM:SS:FF' SMPTE timecode string."""
    total_frames = int(secs * fps)
    ff = total_frames % int(fps)
    total_secs   = total_frames // int(fps)
    ss = total_secs % 60
    mm = (total_secs // 60) % 60
    hh = total_secs // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def run():
    # ── Connect to Resolve ────────────────────────────────────────
    try:
        _resolve = bmd.scriptapp("Resolve")  # noqa: F821  (injected global)
    except Exception:
        _resolve = None

    if _resolve is None:
        print("ERROR: Could not connect to DaVinci Resolve.")
        print("       Make sure Resolve is open with a project loaded.")
        return

    pm       = _resolve.GetProjectManager()
    project  = pm.GetCurrentProject()
    if project is None:
        print("ERROR: No active project found.")
        return

    timeline = project.GetCurrentTimeline()
    if timeline is None:
        print("ERROR: No active timeline. Please open a timeline first.")
        return

    fps_str = timeline.GetSetting("timelineFrameRate") or "25"
    fps     = float(fps_str)
    print(f"Timeline: '{timeline.GetName()}' @ {fps} fps")

    track_idx    = int(STYLE["target_track"])
    inserted     = 0
    errors       = 0

    for chunk in CAPTIONS:
        try:
            start_tc = _timecode(chunk["start"], fps)
            end_tc   = _timecode(chunk["end"],   fps)
            text     = chunk["text"]

            # ── Try to insert a Fusion generator at the right position ──
            clip_info = {
                "startFrame":  _frames(chunk["start"], fps),
                "endFrame":    _frames(chunk["end"],   fps),
                "trackIndex":  track_idx,
                "mediaType":   1,   # video
            }

            item = None

            # Method A: InsertFusionGeneratorIntoTimeline (Resolve 17+)
            try:
                item = timeline.InsertFusionGeneratorIntoTimeline(clip_info)
            except Exception as e_a:
                logger_msg = f"Method A failed: {e_a}"

            # Method B: AppendToTimeline with a Fusion clip dict
            if item is None:
                try:
                    media_pool = project.GetMediaPool()
                    root_bin   = media_pool.GetRootFolder()
                    clip_attrs = {
                        "mediaType": "Fusion",
                        "name": f"Caption_{chunk['index']:03d}",
                        "startFrame": 0,
                        "endFrame": _frames(chunk["end"] - chunk["start"], fps),
                    }
                    item = media_pool.AppendToTimeline([clip_attrs])
                    if isinstance(item, list):
                        item = item[0] if item else None
                except Exception as e_b:
                    pass

            if item is not None:
                # ── Configure the Fusion composition ─────────────
                try:
                    comp = item.GetFusionCompByIndex(0)
                    if comp:
                        text_tool = None
                        tool_list = comp.GetToolList(False, "TextPlus")
                        if tool_list:
                            text_tool = list(tool_list.values())[0]
                        else:
                            text_tool = comp.AddTool("TextPlus", -32768, -32768)

                        if text_tool:
                            text_tool.SetInput("StyledText", text)
                            text_tool.SetInput("Size", STYLE["font_size"])
                            text_tool.SetInput("Bold", 1 if STYLE["font_bold"] else 0)

                            # Position in frame (normalised 0–1)
                            text_tool.SetInput("HorizontalAnchor", STYLE["h_anchor"])
                            text_tool.SetInput("VerticalAnchor",   STYLE["v_anchor"])

                            # Colour: set all text to idle colour; rely on
                            # .ass subtitle overlay for word-level animation
                            idle_c = _col(*STYLE["color_idle"])
                            text_tool.SetInput("Red1",   idle_c["R"])
                            text_tool.SetInput("Green1", idle_c["G"])
                            text_tool.SetInput("Blue1",  idle_c["B"])
                except Exception as e_comp:
                    print(f"  Comp config error for chunk {chunk['index']}: {e_comp}")

                inserted += 1
                print(f"  [OK]  #{chunk['index']:>3}  {start_tc} → {end_tc}  '{text}'")
            else:
                print(f"  [SKIP] #{chunk['index']:>3}  Could not insert clip — "
                      f"see .srt file for manual import.")
                errors += 1

        except Exception as e:
            print(f"  [ERR] #{chunk['index']:>3}  {e}")
            traceback.print_exc()
            errors += 1

    print(f"\\n{'─'*50}")
    print(f"Auto Captions complete: {inserted} inserted, {errors} skipped/errors")
    if errors:
        srt_path = STYLE.get("srt_path", "")
        if srt_path:
            print(f"Import the .srt as subtitles for the skipped chunks:")
            print(f"  File → Import → Subtitles → {srt_path}")
    print(f"{'─'*50}")


run()
'''


def generate_inject_script(
    styled_chunks: List[StyledChunk],
    target_track: int = 2,
    srt_path: str = "",
) -> str:
    """
    Generate a self-contained Python script that inserts caption clips
    into the currently open DaVinci Resolve timeline when run from the
    Scripts menu.

    Args:
        styled_chunks: Output of :func:`~style_engine.build_styled_chunks`.
        target_track:  1-indexed video track to place captions on (default 2).
        srt_path:      Path to the companion .srt file (shown in fallback msg).

    Returns:
        Python source code as a string.
    """
    captions_data = []
    for sc in styled_chunks:
        captions_data.append({
            "index": sc.chunk_index,
            "text":  sc.display_text,
            "start": round(sc.start, 4),
            "end":   round(sc.end, 4),
            "words": [
                {
                    "word":  ws.word,
                    "start": round(ws.start, 4),
                    "end":   round(ws.end, 4),
                }
                for ws in sc.word_styles
            ],
        })

    preset = styled_chunks[0].preset if styled_chunks else None
    style_data = {
        "target_track": target_track,
        "font_size":    preset.font_size    if preset else 0.10,
        "font_bold":    preset.font_bold    if preset else True,
        "h_anchor":     preset.h_anchor     if preset else 0.5,
        "v_anchor":     preset.v_anchor     if preset else 0.85,
        "color_idle":   list(preset.color_idle)   if preset else [1, 1, 1],
        "color_active": list(preset.color_active) if preset else [1, 0.88, 0],
        "scale_active": preset.scale_active if preset else 1.12,
        "srt_path":     srt_path,
    }

    captions_repr = json.dumps(captions_data, ensure_ascii=False, indent=2)
    style_repr    = json.dumps(style_data,    ensure_ascii=False, indent=2)

    return (
        _INJECT_SCRIPT_HEADER
        + f"CAPTIONS = {captions_repr}\n\n"
        + f"STYLE = {style_repr}\n"
        + _INJECT_SCRIPT_BODY
    )


def deploy_inject_script(script_content: str, script_name: str = "AutoCaptions_Run") -> Path:
    """
    Write the inject script to Resolve's Utility Scripts folder so it
    appears under Workspace → Scripts in DaVinci Resolve (free or Studio).

    Args:
        script_content: Python source returned by :func:`generate_inject_script`.
        script_name:    Filename without extension (default ``AutoCaptions_Run``).

    Returns:
        Absolute path to the deployed ``.py`` file.

    Raises:
        OSError: If the scripts directory cannot be created or written to.
    """
    scripts_dir = _resolve_scripts_dir()
    scripts_dir.mkdir(parents=True, exist_ok=True)

    dest = scripts_dir / f"{script_name}.py"
    dest.write_text(script_content, encoding="utf-8")
    logger.info("Inject script deployed: %s", dest)
    return dest


# ─── SRT export ───────────────────────────────────────────────────────────────

def _srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format ``HH:MM:SS,mmm``."""
    ms  = int(round(seconds * 1000))
    hh  = ms // 3_600_000;  ms %= 3_600_000
    mm  = ms // 60_000;     ms %= 60_000
    ss  = ms // 1_000;      ms %= 1_000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def generate_srt(styled_chunks: List[StyledChunk]) -> str:
    """
    Generate a plain ``.srt`` subtitle string from styled chunks.

    Args:
        styled_chunks: Output of :func:`~style_engine.build_styled_chunks`.

    Returns:
        SRT file content as a string.
    """
    lines = []
    for i, sc in enumerate(styled_chunks, start=1):
        lines.append(str(i))
        lines.append(
            f"{_srt_timestamp(sc.start)} --> {_srt_timestamp(sc.end)}"
        )
        lines.append(sc.display_text)
        lines.append("")   # blank line separator
    return "\n".join(lines)


# ─── ASS export (with karaoke word-highlight timing) ──────────────────────────

_ASS_HEADER = """\
[Script Info]
Title: Auto Captions
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
Timer: 100.0000

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Open Sans,72,&H00FFFFFF,&H00FFDF00,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,2,2,10,10,80,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ass_timestamp(seconds: float) -> str:
    """Convert seconds to ASS timestamp ``H:MM:SS.cc`` (centiseconds)."""
    cs  = int(round(seconds * 100))
    hh  = cs // 360_000;  cs %= 360_000
    mm  = cs // 6_000;    cs %= 6_000
    ss  = cs // 100;      cs %= 100
    return f"{hh:d}:{mm:02d}:{ss:02d}.{cs:02d}"


def generate_ass(styled_chunks: List[StyledChunk]) -> str:
    """
    Generate an ASS subtitle string with karaoke timing tags.

    Each word is wrapped in ``{\\k<centiseconds>}`` giving a
    progressive fill / highlight effect compatible with most
    subtitle renderers.  Primary colour = idle word colour;
    Secondary colour = active (highlighted) word colour.

    Args:
        styled_chunks: Output of :func:`~style_engine.build_styled_chunks`.

    Returns:
        ASS file content as a string.
    """
    lines = [_ASS_HEADER]

    for sc in styled_chunks:
        start_ts = _ass_timestamp(sc.start)
        end_ts   = _ass_timestamp(sc.end)

        # Build karaoke text: {\\k<cs>}word
        kara_parts = []
        for ws in sc.word_styles:
            cs = max(1, int(round((ws.end - ws.start) * 100)))
            kara_parts.append(f"{{\\k{cs}}}{ws.word}")

        text = " ".join(kara_parts)
        lines.append(
            f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{text}"
        )

    return "\n".join(lines)


# ─── Convenience: save all outputs ────────────────────────────────────────────

def export_all(
    styled_chunks: List[StyledChunk],
    output_dir: str,
    target_track: int = 2,
    script_name: str = "AutoCaptions_Run",
) -> dict:
    """
    Generate and save all output files (inject script, SRT, ASS) in one call.

    Args:
        styled_chunks: Output of :func:`~style_engine.build_styled_chunks`.
        output_dir:    Directory to save SRT and ASS files.
        target_track:  Video track index for Resolve injection (default 2).
        script_name:   Name of the deployed Resolve script (default
                       ``AutoCaptions_Run``).

    Returns:
        Dict with keys ``'script_path'``, ``'srt_path'``, ``'ass_path'``,
        ``'scripts_dir'``.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── SRT ───────────────────────────────────────────────────────
    srt_path = out / f"{script_name}.srt"
    srt_path.write_text(generate_srt(styled_chunks), encoding="utf-8")
    logger.info("SRT saved: %s", srt_path)

    # ── ASS ───────────────────────────────────────────────────────
    ass_path = out / f"{script_name}.ass"
    ass_path.write_text(generate_ass(styled_chunks), encoding="utf-8")
    logger.info("ASS saved: %s", ass_path)

    # ── Resolve inject script ─────────────────────────────────────
    script_src  = generate_inject_script(
        styled_chunks,
        target_track=target_track,
        srt_path=str(srt_path),
    )
    script_path = deploy_inject_script(script_src, script_name=script_name)
    scripts_dir = _resolve_scripts_dir()

    logger.info(
        "All outputs ready.\n"
        "  Inject script : %s\n"
        "  SRT file      : %s\n"
        "  ASS file      : %s",
        script_path, srt_path, ass_path,
    )

    return {
        "script_path": str(script_path),
        "srt_path":    str(srt_path),
        "ass_path":    str(ass_path),
        "scripts_dir": str(scripts_dir),
    }
