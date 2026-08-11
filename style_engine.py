"""
style_engine.py
───────────────
Converts :class:`~segmenter.CaptionChunk` objects into styled data
carrying per-word color/scale states and a frame-accurate keyframe map.

This module does **not** interact with DaVinci Resolve directly; it only
produces the data structures that :mod:`resolve_bridge` consumes.

Style Presets
─────────────
  "CapTik Bold"  — white text, yellow active word, bold drop-shadow.
  "Neon Pop"     — dark-blue idle, cyan active, stronger scale bounce.
  "Minimal"      — light-grey idle, pure-white bold active, soft shadow.

Adding a new preset
───────────────────
  1. Create a :class:`StylePreset` instance.
  2. Add it to the ``PRESETS`` dict with a unique key.
  The new preset will automatically appear in the UI dropdown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from asr_engine import WordToken
from segmenter import CaptionChunk

logger = logging.getLogger(__name__)

# Colour type: (R, G, B) each in the 0.0 – 1.0 range (Resolve / Fusion native)
Color = Tuple[float, float, float]


# ─── Style preset definition ──────────────────────────────────────────────────

@dataclass
class StylePreset:
    """
    All visual parameters that define a caption style.

    Resolve / Fusion Text+ uses normalised values for most properties
    (0.0 – 1.0 for colours and layout anchors; point size for font_size).
    """
    name: str

    # Typography
    font_face: str  = "Open Sans"
    font_size: float = 0.10        # relative size (≈ 10% of frame height)
    font_bold: bool  = True

    # Colours (idle = all words not yet spoken / already spoken)
    color_idle:   Color = (1.00, 1.00, 1.00)   # white
    color_active: Color = (1.00, 0.88, 0.00)   # yellow
    color_shadow: Color = (0.00, 0.00, 0.00)   # black

    # Animation
    scale_idle:   float = 1.00
    scale_active: float = 1.12

    # Layout (normalised: 0=left/top  1=right/bottom  0.5=center)
    h_anchor: float = 0.50   # horizontal: centred
    v_anchor: float = 0.85   # vertical: lower-third

    # Shadow / outline
    shadow_enabled:  bool  = True
    shadow_softness: float = 0.05
    outline_enabled: bool  = False
    outline_width:   float = 0.00


# ─── Built-in presets ─────────────────────────────────────────────────────────

PRESETS: Dict[str, StylePreset] = {
    "CapTik Bold": StylePreset(
        name="CapTik Bold",
        font_face="Open Sans",
        font_size=0.10,
        font_bold=True,
        color_idle=(1.00, 1.00, 1.00),
        color_active=(1.00, 0.88, 0.00),
        color_shadow=(0.00, 0.00, 0.00),
        scale_idle=1.00,
        scale_active=1.12,
        shadow_enabled=True,
        shadow_softness=0.05,
        h_anchor=0.50,
        v_anchor=0.85,
    ),
    "Neon Pop": StylePreset(
        name="Neon Pop",
        font_face="Montserrat",
        font_size=0.09,
        font_bold=True,
        color_idle=(0.65, 0.65, 0.80),
        color_active=(0.00, 1.00, 0.95),
        color_shadow=(0.00, 0.00, 0.18),
        scale_idle=1.00,
        scale_active=1.16,
        shadow_enabled=True,
        shadow_softness=0.06,
        h_anchor=0.50,
        v_anchor=0.82,
    ),
    "Minimal": StylePreset(
        name="Minimal",
        font_face="Inter",
        font_size=0.08,
        font_bold=False,
        color_idle=(0.80, 0.80, 0.80),
        color_active=(1.00, 1.00, 1.00),
        color_shadow=(0.00, 0.00, 0.00),
        scale_idle=1.00,
        scale_active=1.05,
        shadow_enabled=True,
        shadow_softness=0.03,
        h_anchor=0.50,
        v_anchor=0.88,
    ),
}

DEFAULT_PRESET = "CapTik Bold"


# ─── Per-word styled data ─────────────────────────────────────────────────────

@dataclass
class WordStyle:
    """Visual state data for a single word within a chunk."""
    word:         str
    start:        float
    end:          float
    word_index:   int           # 0-based index within the chunk
    color_idle:   Color
    color_active: Color
    scale_idle:   float
    scale_active: float


@dataclass
class StyledChunk:
    """
    A :class:`~segmenter.CaptionChunk` enriched with style and keyframe data.

    Attributes:
        chunk:        The underlying :class:`~segmenter.CaptionChunk`.
        preset:       The :class:`StylePreset` applied.
        word_styles:  Per-word style descriptors (one entry per word in chunk).
        keyframes:    ``{absolute_frame: active_word_index}`` mapping used by
                      the Resolve bridge to know which word to highlight at
                      each frame.
        display_text: Space-joined text string for the Text+ ``StyledText`` input.
    """
    chunk:        CaptionChunk
    preset:       StylePreset
    word_styles:  List[WordStyle]
    keyframes:    Dict[int, int]   # absolute_frame → active_word_index
    display_text: str

    # ── pass-through helpers ──────────────────────────────────────

    @property
    def start(self) -> float:
        return self.chunk.start

    @property
    def end(self) -> float:
        return self.chunk.end

    @property
    def duration(self) -> float:
        return self.chunk.duration

    @property
    def chunk_index(self) -> int:
        return self.chunk.chunk_index

    def active_word_at_time(self, t: float) -> int:
        """Return the 0-based index of the word active at time *t* (seconds)."""
        for i, ws in enumerate(self.word_styles):
            if ws.start <= t < ws.end:
                return i
        # Default: first word before chunk starts, last after it ends
        if t < self.start:
            return 0
        return len(self.word_styles) - 1


# ─── Builder ──────────────────────────────────────────────────────────────────

def build_styled_chunks(
    chunks: List[CaptionChunk],
    preset_name: str = DEFAULT_PRESET,
    fps: float = 25.0,
) -> List[StyledChunk]:
    """
    Convert a list of :class:`~segmenter.CaptionChunk` objects into
    :class:`StyledChunk` objects ready for Resolve injection.

    This function builds the ``keyframes`` dict — a mapping of every
    absolute timeline frame to the index of the word that should be
    highlighted at that frame.  The Resolve bridge uses this to set
    word colours without any real-time computation.

    Args:
        chunks:      Output of :func:`~segmenter.segment_words`.
        preset_name: Name of the style preset (must be a key of :data:`PRESETS`).
        fps:         Timeline frames-per-second (used for frame ↔ time conversion).

    Returns:
        List of :class:`StyledChunk` objects.
    """
    preset = PRESETS.get(preset_name)
    if preset is None:
        logger.warning(
            "Unknown preset '%s', falling back to '%s'.",
            preset_name, DEFAULT_PRESET,
        )
        preset = PRESETS[DEFAULT_PRESET]

    logger.info(
        "Building style data — %d chunks, preset='%s', fps=%.2f",
        len(chunks), preset.name, fps,
    )

    styled: List[StyledChunk] = []

    for chunk in chunks:
        word_styles: List[WordStyle] = []
        keyframes:   Dict[int, int]  = {}

        for i, token in enumerate(chunk.words):
            ws = WordStyle(
                word=token.word,
                start=token.start,
                end=token.end,
                word_index=i,
                color_idle=preset.color_idle,
                color_active=preset.color_active,
                scale_idle=preset.scale_idle,
                scale_active=preset.scale_active,
            )
            word_styles.append(ws)

            # Frame-level keyframe map (absolute frames on the timeline)
            start_frame = int(token.start * fps)
            end_frame   = max(start_frame + 1, int(token.end * fps))
            for frame in range(start_frame, end_frame):
                keyframes[frame] = i

        styled.append(StyledChunk(
            chunk=chunk,
            preset=preset,
            word_styles=word_styles,
            keyframes=keyframes,
            display_text=" ".join(ws.word for ws in word_styles),
        ))

    logger.info("Style data built for %d chunks.", len(styled))
    return styled


# ─── Helpers ──────────────────────────────────────────────────────────────────

def list_presets() -> List[str]:
    """Return the names of all built-in style presets (for UI dropdowns)."""
    return list(PRESETS.keys())


def color_to_hex(color: Color) -> str:
    """Convert a normalised RGB tuple to a hex string (e.g. ``#FFDD00``)."""
    r, g, b = (int(c * 255) for c in color)
    return f"#{r:02X}{g:02X}{b:02X}"


def color_to_resolve_dict(color: Color) -> dict:
    """Convert a normalised RGB tuple to a Resolve/Fusion colour dict."""
    r, g, b = color
    return {"R": r, "G": g, "B": b, "A": 1.0}
