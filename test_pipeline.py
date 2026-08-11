"""
test_pipeline.py
────────────────
Self-contained test that verifies the full ASR→Segment→Style pipeline
using SYNTHETIC word data (no real audio or API calls needed).

Run:
    python test_pipeline.py

Expected output: word-timed transcript table + caption chunks printed to console.
"""

import sys
# Force UTF-8 so Indic script and box-drawing chars display correctly on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")

# ── Make sure we can import all local modules ──────────────────────────────────
print("\n" + "═"*60)
print("  Auto Captions Tool — Pipeline Verification")
print("═"*60)

errors = []

for module in ["audio_extractor", "asr_engine", "segmenter", "style_engine", "resolve_bridge", "main"]:
    try:
        __import__(module)
        print(f"  ✅  import {module}")
    except ImportError as e:
        print(f"  ❌  import {module}  →  {e}")
        errors.append((module, str(e)))

if errors:
    print(f"\n  {len(errors)} import(s) failed — check requirements.txt is installed.")
    print("  Run: pip install -r requirements.txt")
    sys.exit(1)

print()

# ── Synthetic transcript ───────────────────────────────────────────────────────
from asr_engine import WordToken
from segmenter import segment_words, print_chunks
from style_engine import build_styled_chunks, list_presets, color_to_hex
from resolve_bridge import generate_srt, generate_ass, generate_inject_script

# Simulate a 10-second sentence with natural pauses
SYNTHETIC_WORDS = [
    # Chunk A — fast run of 5 words
    WordToken("The",      0.00, 0.18),
    WordToken("quick",    0.20, 0.42),
    WordToken("brown",    0.44, 0.68),
    WordToken("fox",      0.70, 0.88),
    WordToken("jumps",    0.90, 1.20),
    # 0.8s pause → new chunk
    WordToken("over",     2.00, 2.30),
    WordToken("the",      2.32, 2.46),
    WordToken("lazy",     2.48, 2.80),
    WordToken("dog",      2.82, 3.10),
    # 1.5s pause → new chunk
    WordToken("నమస్కారం", 4.60, 5.10),   # Telugu: "Namaskaram"
    WordToken("ఎలా",     5.15, 5.45),   # Telugu: "Ela" (how)
    WordToken("ఉన్నారు", 5.50, 6.20),   # Telugu: "Unnaru" (are you)
    # short gap
    WordToken("नमस्ते",   6.50, 6.90),   # Hindi: "Namaste"
    WordToken("दुनिया",   6.95, 7.40),   # Hindi: "Duniya" (world)
]

print("─"*60)
print("  SYNTHETIC WORD-TIMED TRANSCRIPT")
print("─"*60)
for w in SYNTHETIC_WORDS:
    print(f"  [{w.start:>5.2f}s → {w.end:>5.2f}s]  {w.word}")
print()

# ── Segmentation ──────────────────────────────────────────────────────────────
print("─"*60)
print("  CAPTION CHUNKS  (max 5 words, pause threshold 0.5s)")
print("─"*60)

chunks = segment_words(SYNTHETIC_WORDS, max_words=5, pause_threshold=0.5)
print_chunks(chunks)

assert len(chunks) >= 3, f"Expected ≥3 chunks, got {len(chunks)}"
print(f"  ✅  Segmenter: {len(chunks)} chunks produced (expected ≥ 3)")
print()

# ── Style engine ──────────────────────────────────────────────────────────────
print("─"*60)
print("  STYLED CHUNKS (preset: CapTik Bold, fps=25)")
print("─"*60)

styled = build_styled_chunks(chunks, preset_name="CapTik Bold", fps=25.0)

for sc in styled:
    active_hex = color_to_hex(sc.preset.color_active)
    idle_hex   = color_to_hex(sc.preset.color_idle)
    print(f"  Chunk #{sc.chunk_index}  [{sc.start:.2f}s → {sc.end:.2f}s]")
    print(f"    Text      : '{sc.display_text}'")
    print(f"    Words     : {len(sc.word_styles)}")
    print(f"    Keyframes : {len(sc.keyframes)} frames mapped")
    print(f"    Colors    : idle={idle_hex}  active={active_hex}")

    # Spot-check: keyframes exist for each word's time range
    for ws in sc.word_styles:
        mid_frame = int(((ws.start + ws.end) / 2) * 25.0)
        assert mid_frame in sc.keyframes, \
            f"Missing keyframe at frame {mid_frame} for word '{ws.word}'"
    print(f"    ✅  All word keyframes verified")
    print()

print(f"  ✅  Style engine: {len(styled)} styled chunks OK")
print()

# ── SRT generation ────────────────────────────────────────────────────────────
print("─"*60)
print("  SRT OUTPUT PREVIEW")
print("─"*60)
srt = generate_srt(styled)
for line in srt.split("\n")[:20]:   # show first 20 lines
    print(f"  {line}")
print()

# ── ASS generation ────────────────────────────────────────────────────────────
print("─"*60)
print("  ASS (karaoke) OUTPUT PREVIEW")
print("─"*60)
ass = generate_ass(styled)
for line in ass.split("\n")[-len(chunks)-2:]:
    print(f"  {line}")
print()

# ── Inject script generation ──────────────────────────────────────────────────
print("─"*60)
print("  RESOLVE INJECT SCRIPT PREVIEW (first 30 lines)")
print("─"*60)
script = generate_inject_script(styled, target_track=2)
for i, line in enumerate(script.split("\n")[:30]):
    print(f"  {i+1:>3} │ {line}")
print("       ... (script truncated for brevity)")
print()

# ── All presets check ─────────────────────────────────────────────────────────
print("─"*60)
print("  PRESET AVAILABILITY")
print("─"*60)
for name in list_presets():
    styled_test = build_styled_chunks(chunks, preset_name=name, fps=25.0)
    print(f"  ✅  '{name}' — OK")
print()

# ── Final summary ─────────────────────────────────────────────────────────────
print("═"*60)
print("  ALL TESTS PASSED ✅")
print(f"  {len(SYNTHETIC_WORDS)} words  →  {len(chunks)} chunks  →  {len(styled)} styled chunks")
print("  SRT, ASS, and inject script generation all OK.")
print("═"*60 + "\n")
