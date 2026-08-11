"""
segmenter.py
────────────
Groups a flat list of :class:`~asr_engine.WordToken` objects into
short caption chunks suitable for on-screen display (CapCut / TikTok style).

Splitting logic (applied in priority order)
───────────────────────────────────────────
  1. **Natural pause** — gap between consecutive words > ``pause_threshold``
     seconds triggers a split (respects speech rhythm).
  2. **Max words**     — chunk can hold at most ``max_words`` words.
  3. **Max chars**     — chunk text cannot exceed ``max_chars`` characters
     (prevents long words from spilling off-screen).

Minimum words guard: a chunk must have at least ``min_words`` words before
a pause-based split is honoured, so one-word "chunks" caused by brief
silence artefacts are merged into the next chunk.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

from asr_engine import WordToken

logger = logging.getLogger(__name__)

# ─── Segmentation defaults (all tunable from UI / CLI) ────────────────────────
DEFAULT_MAX_WORDS:       int   = 5
DEFAULT_MAX_CHARS:       int   = 40
DEFAULT_PAUSE_THRESHOLD: float = 0.5   # seconds
DEFAULT_MIN_WORDS:       int   = 1


# ─── Data model ───────────────────────────────────────────────────────────────

@dataclass
class CaptionChunk:
    """
    A group of 1–5 words that will appear together on-screen.

    Attributes:
        words:       Ordered list of :class:`WordToken` objects.
        chunk_index: Zero-based position in the full caption sequence.
    """
    words:       List[WordToken]
    chunk_index: int

    # ── Computed properties ───────────────────────────────────────

    @property
    def start(self) -> float:
        """Start time in seconds (from the first word)."""
        return self.words[0].start if self.words else 0.0

    @property
    def end(self) -> float:
        """End time in seconds (from the last word)."""
        return self.words[-1].end if self.words else 0.0

    @property
    def duration(self) -> float:
        """Chunk duration in seconds."""
        return self.end - self.start

    @property
    def text(self) -> str:
        """Space-joined display text."""
        return " ".join(w.word for w in self.words)

    @property
    def char_count(self) -> int:
        """Total character count including spaces."""
        return len(self.text)

    def __repr__(self) -> str:
        return (
            f"CaptionChunk(#{self.chunk_index}: "
            f"'{self.text}' "
            f"[{self.start:.2f}s → {self.end:.2f}s])"
        )


# ─── Core segmenter ───────────────────────────────────────────────────────────

def segment_words(
    words: List[WordToken],
    max_words:       int   = DEFAULT_MAX_WORDS,
    max_chars:       int   = DEFAULT_MAX_CHARS,
    pause_threshold: float = DEFAULT_PAUSE_THRESHOLD,
    min_words:       int   = DEFAULT_MIN_WORDS,
) -> List[CaptionChunk]:
    """
    Group *words* into a sequence of :class:`CaptionChunk` objects.

    Args:
        words:           Flat list of :class:`~asr_engine.WordToken` objects
                         (as returned by any :class:`~asr_engine.ASRBackend`).
        max_words:       Maximum number of words per chunk (default 5).
        max_chars:       Maximum characters per chunk (default 40).
        pause_threshold: Inter-word gap (in seconds) that triggers a split
                         (default 0.5 s).
        min_words:       Minimum words in the current group before a
                         pause-based split is allowed (default 1).

    Returns:
        Ordered list of :class:`CaptionChunk` objects.
    """
    if not words:
        logger.warning("segment_words received an empty word list.")
        return []

    chunks:        List[CaptionChunk] = []
    current_group: List[WordToken]    = []

    # ── helper: finalise the current group ────────────────────────
    def _flush() -> None:
        nonlocal current_group
        if current_group:
            chunks.append(CaptionChunk(
                words=list(current_group),
                chunk_index=len(chunks),
            ))
            current_group = []

    for token in words:
        clean_word = token.word.strip()
        if not clean_word:
            continue   # skip empty/whitespace-only tokens

        # ── Determine whether to split BEFORE this word ───────────
        if current_group:
            gap          = token.start - current_group[-1].end
            current_text = " ".join(w.word for w in current_group)

            split_pause    = gap >= pause_threshold and len(current_group) >= min_words
            split_maxwords = len(current_group) >= max_words
            split_maxchars = len(current_text) + 1 + len(clean_word) > max_chars

            if split_pause or split_maxwords or split_maxchars:
                reason = (
                    "pause" if split_pause
                    else "max-words" if split_maxwords
                    else "max-chars"
                )
                logger.debug(
                    "Split [%s] before '%s' (gap=%.2fs, words=%d, chars=%d)",
                    reason, clean_word, gap, len(current_group), len(current_text),
                )
                _flush()

        current_group.append(token)

    _flush()   # finalise the last group

    # ── Summary log ───────────────────────────────────────────────
    if chunks:
        avg_words = sum(len(c.words) for c in chunks) / len(chunks)
        avg_dur   = sum(c.duration    for c in chunks) / len(chunks)
        logger.info(
            "Segmented %d words → %d chunks "
            "(avg %.1f words/chunk, avg %.2fs/chunk)",
            len(words), len(chunks), avg_words, avg_dur,
        )
    return chunks


# ─── Utility helpers ──────────────────────────────────────────────────────────

def print_chunks(chunks: List[CaptionChunk]) -> None:
    """Pretty-print all chunks to stdout (useful for CLI verification)."""
    print(f"\n{'─'*60}")
    print(f"  {len(chunks)} caption chunks")
    print(f"{'─'*60}")
    for c in chunks:
        words_fmt = "  ".join(
            f"\033[93m{w.word}\033[0m" for w in c.words
        )
        print(f"  #{c.chunk_index:>3}  [{c.start:>6.2f}s → {c.end:>6.2f}s]  {words_fmt}")
    print(f"{'─'*60}\n")
