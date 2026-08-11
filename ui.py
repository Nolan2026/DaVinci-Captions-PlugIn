"""
ui.py
─────
Tkinter desktop UI for the Auto Captions tool.

Design goals
────────────
  • Dark, modern aesthetic — charcoal background, accent colours, rounded
    element feel via padx/pady and custom styles.
  • Fully non-blocking: transcription runs on a daemon thread; the UI
    stays responsive via a thread-safe queue polled by ``after()``.
  • Live log console: word-timed transcript lines stream in real time.
  • Clear next-step instructions displayed after a successful run.

Run standalone:
    python ui.py
"""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from asr_engine import list_backends
from style_engine import list_presets
from main import run_pipeline, PipelineResult

# ─── Colour palette ───────────────────────────────────────────────────────────
BG_DARK    = "#1A1B26"   # main window background
BG_PANEL   = "#24253A"   # card / panel background
BG_INPUT   = "#2D2E48"   # entry / combobox background
FG_MAIN    = "#C0CAF5"   # primary text
FG_DIM     = "#6B7280"   # secondary / placeholder text
ACCENT     = "#7AA2F7"   # button / active accent (blue)
ACCENT_ALT = "#BB9AF7"   # secondary accent (purple)
SUCCESS    = "#9ECE6A"   # green
WARNING    = "#E0AF68"   # amber
ERROR_COL  = "#F7768E"   # red
LOG_FG     = "#73DACA"   # log text (teal)
LOG_BG     = "#13141F"   # log panel background

FONT_H1    = ("Segoe UI", 18, "bold")
FONT_H2    = ("Segoe UI", 13, "bold")
FONT_BODY  = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO  = ("Cascadia Code", 9)

PADY_SECTION = 10
PADX_SECTION = 18


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _make_label(parent, text: str, font=FONT_BODY, fg=FG_MAIN, **kw) -> tk.Label:
    return tk.Label(parent, text=text, font=font, fg=fg,
                    bg=parent["bg"], **kw)


def _make_entry(parent, textvariable=None, width=40) -> tk.Entry:
    return tk.Entry(
        parent, textvariable=textvariable, width=width,
        bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN,
        relief="flat", font=FONT_BODY,
        highlightthickness=1, highlightbackground=BG_PANEL,
        highlightcolor=ACCENT,
    )


def _make_combo(parent, textvariable, values, width=20) -> ttk.Combobox:
    cb = ttk.Combobox(
        parent, textvariable=textvariable,
        values=values, width=width, state="readonly",
        font=FONT_BODY,
    )
    return cb


def _make_button(
    parent, text: str, command, bg=ACCENT, fg="#FFFFFF",
    padx=20, pady=8, **kw
) -> tk.Button:
    return tk.Button(
        parent, text=text, command=command,
        bg=bg, fg=fg, activebackground=ACCENT_ALT,
        activeforeground="#FFFFFF",
        relief="flat", cursor="hand2",
        font=("Segoe UI", 10, "bold"),
        padx=padx, pady=pady,
        **kw,
    )


# ─── Main Application Window ──────────────────────────────────────────────────

class AutoCaptionsApp(tk.Tk):
    """
    Main application window.

    Layout (top → bottom)
    ─────────────────────
      Header bar (title + subtitle)
      ─────────────────────────────
      [Input section]
        Video file picker
        Output folder picker
      [Settings section]
        Language | Backend | Preset | Track | FPS
        Max words | Pause threshold
      [Action bar]
        Generate Captions button   |  progress bar  |  status label
      [Log console]
        Scrollable live log
      [Result panel]
        Shows output paths + "next step" instructions after success
    """

    def __init__(self):
        super().__init__()
        self.title("Auto Captions — CapCut-style for DaVinci Resolve")
        self.geometry("900x820")
        self.resizable(True, True)
        self.configure(bg=BG_DARK)
        self.minsize(700, 600)

        # ── State ─────────────────────────────────────────────────
        self._video_path  = tk.StringVar()
        self._output_dir  = tk.StringVar()
        self._language    = tk.StringVar(value="auto")
        self._backend     = tk.StringVar(value="faster-whisper")
        self._preset      = tk.StringVar(value="CapTik Bold")
        self._track       = tk.IntVar(value=2)
        self._fps         = tk.DoubleVar(value=25.0)
        self._max_words   = tk.IntVar(value=5)
        self._pause_thr   = tk.DoubleVar(value=0.5)

        self._running     = False
        self._msg_queue: queue.Queue = queue.Queue()

        self._apply_ttk_styles()
        self._build_ui()
        self._poll_queue()   # start queue polling

    # ── TTK style ─────────────────────────────────────────────────

    def _apply_ttk_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TCombobox",
                        fieldbackground=BG_INPUT,
                        background=BG_INPUT,
                        foreground=FG_MAIN,
                        selectbackground=ACCENT,
                        selectforeground="#FFFFFF",
                        arrowcolor=FG_MAIN,
                        bordercolor=BG_PANEL,
                        lightcolor=BG_PANEL,
                        darkcolor=BG_PANEL)
        style.map("TCombobox", fieldbackground=[("readonly", BG_INPUT)])

        style.configure("Horizontal.TProgressbar",
                        troughcolor=BG_PANEL,
                        background=ACCENT,
                        bordercolor=BG_DARK,
                        lightcolor=ACCENT,
                        darkcolor=ACCENT_ALT)

    # ── UI builder ────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header ────────────────────────────────────────────────
        header = tk.Frame(self, bg="#0F0F1A", pady=16)
        header.pack(fill="x")

        tk.Label(
            header, text="🎬  Auto Captions",
            font=("Segoe UI", 20, "bold"),
            fg=ACCENT, bg="#0F0F1A",
        ).pack()
        tk.Label(
            header,
            text="CapCut-style word highlights • DaVinci Resolve (free) compatible",
            font=FONT_SMALL, fg=FG_DIM, bg="#0F0F1A",
        ).pack()

        # ── Scrollable content area ────────────────────────────────
        canvas_frame = tk.Frame(self, bg=BG_DARK)
        canvas_frame.pack(fill="both", expand=True)

        scrollbar = tk.Scrollbar(canvas_frame, bg=BG_DARK, troughcolor=BG_PANEL)
        scrollbar.pack(side="right", fill="y")

        self._canvas = tk.Canvas(
            canvas_frame, bg=BG_DARK, highlightthickness=0,
            yscrollcommand=scrollbar.set,
        )
        self._canvas.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self._canvas.yview)

        self._content = tk.Frame(self._canvas, bg=BG_DARK)
        self._canvas.create_window((0, 0), window=self._content, anchor="nw")
        self._content.bind("<Configure>", lambda e: self._canvas.configure(
            scrollregion=self._canvas.bbox("all")
        ))
        self._canvas.bind("<MouseWheel>", lambda e: self._canvas.yview_scroll(
            int(-1 * (e.delta / 120)), "units"
        ))

        # ── Sections ──────────────────────────────────────────────
        self._build_input_section(self._content)
        self._build_settings_section(self._content)
        self._build_action_bar(self._content)
        self._build_log_console(self._content)
        self._build_result_panel(self._content)

    # ── Input section ─────────────────────────────────────────────

    def _build_input_section(self, parent):
        card = self._make_card(parent, "📂  Input")

        # Video file
        row1 = tk.Frame(card, bg=BG_PANEL)
        row1.pack(fill="x", pady=(0, 8))
        _make_label(row1, "Video / Audio file:", font=FONT_BODY).pack(
            side="left", padx=(0, 8)
        )
        _make_entry(row1, textvariable=self._video_path, width=52).pack(
            side="left", padx=(0, 6)
        )
        _make_button(
            row1, "Browse…", self._browse_video,
            bg=BG_INPUT, fg=FG_MAIN, padx=10, pady=4,
        ).pack(side="left")

        # Output dir
        row2 = tk.Frame(card, bg=BG_PANEL)
        row2.pack(fill="x")
        _make_label(row2, "Output folder:       ", font=FONT_BODY).pack(
            side="left", padx=(0, 8)
        )
        _make_entry(row2, textvariable=self._output_dir, width=52).pack(
            side="left", padx=(0, 6)
        )
        _make_button(
            row2, "Browse…", self._browse_output,
            bg=BG_INPUT, fg=FG_MAIN, padx=10, pady=4,
        ).pack(side="left")
        _make_label(
            row2, "  (leave blank: same folder as video)",
            font=FONT_SMALL, fg=FG_DIM,
        ).pack(side="left")

    # ── Settings section ──────────────────────────────────────────

    def _build_settings_section(self, parent):
        card = self._make_card(parent, "⚙️  Settings")

        grid = tk.Frame(card, bg=BG_PANEL)
        grid.pack(fill="x")

        def _lbl(text, row, col):
            _make_label(grid, text, font=FONT_SMALL, fg=FG_DIM).grid(
                row=row, column=col, sticky="w", padx=(0, 4), pady=3
            )

        def _combo(var, vals, row, col, w=18):
            _make_combo(grid, var, vals, width=w).grid(
                row=row, column=col + 1, sticky="w", padx=(0, 20), pady=3
            )

        def _spin(var, from_, to, inc, row, col, w=6, fmt=None):
            sb = tk.Spinbox(
                grid, textvariable=var,
                from_=from_, to=to, increment=inc, width=w,
                bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN,
                relief="flat", font=FONT_BODY,
                buttonbackground=BG_PANEL,
            )
            if fmt:
                sb.config(format=fmt)
            sb.grid(row=row, column=col + 1, sticky="w", padx=(0, 20), pady=3)

        _lbl("Language",        0, 0)
        _combo(self._language,  ["auto", "en", "hi", "te"], 0, 0, w=12)

        _lbl("ASR Backend",     0, 2)
        _combo(self._backend,   list_backends(), 0, 2, w=18)

        _lbl("Style Preset",    0, 4)
        _combo(self._preset,    list_presets(),  0, 4, w=14)

        _lbl("Resolve Track",   1, 0)
        _spin(self._track,      1, 20, 1, 1, 0, w=5)

        _lbl("Timeline FPS",    1, 2)
        _spin(self._fps,        12, 120, 0.001, 1, 2, w=7, fmt="%.3f")

        _lbl("Max words/chunk", 1, 4)
        _spin(self._max_words,  2, 10,  1, 1, 4, w=5)

        _lbl("Pause threshold", 2, 0)
        row_pause = tk.Frame(card, bg=BG_PANEL)
        row_pause.pack(fill="x", pady=(6, 0))
        _make_label(
            row_pause, "Pause threshold (s):  ", font=FONT_SMALL, fg=FG_DIM
        ).pack(side="left")
        tk.Spinbox(
            row_pause, textvariable=self._pause_thr,
            from_=0.1, to=3.0, increment=0.1, width=6,
            bg=BG_INPUT, fg=FG_MAIN, insertbackground=FG_MAIN,
            relief="flat", font=FONT_BODY, format="%.1f",
            buttonbackground=BG_PANEL,
        ).pack(side="left", padx=(0, 16))
        _make_label(
            row_pause,
            "← gap between words (in seconds) that starts a new caption chunk",
            font=FONT_SMALL, fg=FG_DIM,
        ).pack(side="left")

    # ── Action bar ────────────────────────────────────────────────

    def _build_action_bar(self, parent):
        bar = self._make_card(parent, "")

        top = tk.Frame(bar, bg=BG_PANEL)
        top.pack(fill="x")

        self._generate_btn = _make_button(
            top, "▶  Generate Captions", self._on_generate,
            bg=ACCENT, fg="#FFFFFF", padx=24, pady=10,
        )
        self._generate_btn.pack(side="left")

        self._status_lbl = _make_label(
            top, "Ready.", font=FONT_SMALL, fg=FG_DIM
        )
        self._status_lbl.pack(side="left", padx=20)

        # Progress bar
        self._progress = ttk.Progressbar(
            bar, orient="horizontal", mode="determinate",
            style="Horizontal.TProgressbar",
        )
        self._progress.pack(fill="x", pady=(10, 0))

    # ── Log console ───────────────────────────────────────────────

    def _build_log_console(self, parent):
        card = self._make_card(parent, "📋  Live Log")

        self._log_text = tk.Text(
            card,
            height=14,
            bg=LOG_BG, fg=LOG_FG,
            font=FONT_MONO,
            relief="flat",
            wrap="word",
            state="disabled",
            selectbackground=ACCENT,
        )
        self._log_text.pack(fill="both", expand=True)

        # Tag colours for structured log output
        self._log_text.tag_config("INFO",    foreground=LOG_FG)
        self._log_text.tag_config("WARNING", foreground=WARNING)
        self._log_text.tag_config("ERROR",   foreground=ERROR_COL)
        self._log_text.tag_config("SUCCESS", foreground=SUCCESS)
        self._log_text.tag_config("WORD",    foreground=FG_MAIN)
        self._log_text.tag_config("DIM",     foreground=FG_DIM)

        sb = tk.Scrollbar(card, command=self._log_text.yview)
        sb.pack(side="right", fill="y")
        self._log_text.config(yscrollcommand=sb.set)

    # ── Result panel ──────────────────────────────────────────────

    def _build_result_panel(self, parent):
        card = self._make_card(parent, "✅  Results & Next Steps")
        self._result_card = card.master  # hide/show the whole card frame

        self._result_text = tk.Text(
            card,
            height=8,
            bg=BG_PANEL, fg=FG_MAIN,
            font=FONT_BODY,
            relief="flat",
            wrap="word",
            state="disabled",
        )
        self._result_text.pack(fill="both", expand=True)
        self._result_text.tag_config("bold",    font=("Segoe UI", 10, "bold"))
        self._result_text.tag_config("accent",  foreground=ACCENT)
        self._result_text.tag_config("success", foreground=SUCCESS)
        self._result_text.tag_config("warn",    foreground=WARNING)
        self._result_text.tag_config("path",    foreground=ACCENT_ALT,
                                     font=FONT_MONO)

    # ── Card helper ───────────────────────────────────────────────

    def _make_card(self, parent, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=BG_DARK)
        outer.pack(fill="x", padx=PADX_SECTION, pady=(0, PADY_SECTION))

        if title:
            _make_label(outer, title, font=FONT_H2, fg=ACCENT).pack(
                anchor="w", pady=(8, 4)
            )

        inner = tk.Frame(outer, bg=BG_PANEL, padx=14, pady=10)
        inner.pack(fill="x")
        return inner

    # ── File dialogs ──────────────────────────────────────────────

    def _browse_video(self):
        from audio_extractor import supported_extensions
        exts = " ".join(f"*{e}" for e in sorted(supported_extensions()))
        path = filedialog.askopenfilename(
            title="Select Video or Audio File",
            filetypes=[
                ("Video / Audio files", exts),
                ("All files", "*.*"),
            ],
        )
        if path:
            self._video_path.set(path)
            if not self._output_dir.get():
                self._output_dir.set(str(Path(path).parent))

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self._output_dir.set(path)

    # ── Generate action ───────────────────────────────────────────

    def _on_generate(self):
        if self._running:
            return

        video = self._video_path.get().strip()
        if not video:
            messagebox.showwarning("No file", "Please select a video or audio file.")
            return

        self._running = True
        self._generate_btn.config(state="disabled", bg=FG_DIM)
        self._progress["value"] = 0
        self._clear_log()
        self._clear_result()
        self._set_status("Starting pipeline…", FG_DIM)

        thread = threading.Thread(target=self._run_pipeline_thread, daemon=True)
        thread.start()

    def _run_pipeline_thread(self):
        """Runs on a background thread — communicates back via ``_msg_queue``."""
        try:
            def progress_cb(fraction: float, msg: str):
                self._msg_queue.put(("progress", fraction, msg))

            result: PipelineResult = run_pipeline(
                video_path=self._video_path.get().strip(),
                language=self._language.get(),
                backend_name=self._backend.get(),
                preset_name=self._preset.get(),
                target_track=self._track.get(),
                output_dir=self._output_dir.get().strip() or None,
                fps=self._fps.get(),
                max_words=self._max_words.get(),
                pause_threshold=self._pause_thr.get(),
                progress_cb=progress_cb,
                verbose=False,
            )
            self._msg_queue.put(("success", result))

        except Exception as exc:
            self._msg_queue.put(("error", str(exc)))

    # ── Queue polling (runs on main thread) ───────────────────────

    def _poll_queue(self):
        try:
            while True:
                msg = self._msg_queue.get_nowait()
                self._handle_message(msg)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _handle_message(self, msg):
        kind = msg[0]

        if kind == "progress":
            _, fraction, text = msg
            self._progress["value"] = fraction * 100
            self._set_status(text, FG_DIM)
            self._log(f"[{int(fraction*100):>3}%]  {text}", "INFO")

        elif kind == "success":
            _, result = msg
            self._progress["value"] = 100
            self._set_status(
                f"✅  Done in {result.elapsed:.1f}s — "
                f"{result.chunk_count} captions generated",
                SUCCESS,
            )
            self._log("\n✅  Pipeline complete!", "SUCCESS")
            self._log(f"    Words:    {result.word_count}", "INFO")
            self._log(f"    Chunks:   {result.chunk_count}", "INFO")
            self._log(f"    Duration: {result.duration:.1f}s", "INFO")
            self._show_result(result)
            self._generate_btn.config(state="normal", bg=ACCENT)
            self._running = False

        elif kind == "error":
            _, error_msg = msg
            self._progress["value"] = 0
            self._set_status("❌  Error — see log", ERROR_COL)
            self._log(f"\n❌  ERROR: {error_msg}", "ERROR")
            self._generate_btn.config(state="normal", bg=ACCENT)
            self._running = False

    # ── Log helpers ───────────────────────────────────────────────

    def _log(self, text: str, tag: str = "INFO"):
        self._log_text.config(state="normal")
        self._log_text.insert("end", text + "\n", tag)
        self._log_text.see("end")
        self._log_text.config(state="disabled")

    def _clear_log(self):
        self._log_text.config(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.config(state="disabled")

    def _set_status(self, text: str, color: str = FG_DIM):
        self._status_lbl.config(text=text, fg=color)

    # ── Result panel ──────────────────────────────────────────────

    def _show_result(self, result: PipelineResult):
        txt = self._result_text
        txt.config(state="normal")
        txt.delete("1.0", "end")

        def ins(text, *tags):
            txt.insert("end", text, tags)

        ins("OUTPUT FILES\n", "bold")
        ins("  Resolve Script : ", "")
        ins(result.script_path + "\n", "path")
        ins("  SRT Subtitle   : ", "")
        ins(result.srt_path + "\n", "path")
        ins("  ASS (karaoke)  : ", "")
        ins(result.ass_path + "\n", "path")

        ins("\n▶  INJECT INTO DAVINCI RESOLVE (FREE):\n", "bold")
        ins("  1. Open DaVinci Resolve and load your project.\n", "")
        ins("  2. Open the correct timeline.\n", "")
        ins("  3. Go to  Workspace → Scripts → AutoCaptions_Run\n", "accent")
        ins("  4. The captions will be inserted automatically!\n\n", "success")

        ins("▶  FALLBACK (import .srt manually):\n", "bold")
        ins("  File → Import → Subtitles → select the .srt file above\n", "warn")

        txt.config(state="disabled")

    def _clear_result(self):
        txt = self._result_text
        txt.config(state="normal")
        txt.delete("1.0", "end")
        txt.config(state="disabled")


# ─── Logging bridge (pipe Python logging → log console) ───────────────────────

class _TkLogHandler(logging.Handler):
    """Forwards Python ``logging`` records to the UI log console."""

    def __init__(self, app: AutoCaptionsApp):
        super().__init__()
        self._app = app

    def emit(self, record: logging.LogRecord):
        msg = self.format(record)
        tag = {
            logging.DEBUG:   "DIM",
            logging.INFO:    "INFO",
            logging.WARNING: "WARNING",
            logging.ERROR:   "ERROR",
            logging.CRITICAL:"ERROR",
        }.get(record.levelno, "INFO")
        # Thread-safe: push to queue instead of calling directly
        self._app._msg_queue.put(("log_line", msg, tag))


def _register_log_handler(app: AutoCaptionsApp):
    handler = _TkLogHandler(app)
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    # Patch _handle_message to also handle "log_line" messages
    original = app._handle_message

    def patched(msg):
        if msg[0] == "log_line":
            _, text, tag = msg
            app._log(text, tag)
        else:
            original(msg)

    app._handle_message = patched


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    import logging
    logging.basicConfig(level=logging.INFO)

    app = AutoCaptionsApp()
    _register_log_handler(app)
    app.mainloop()


if __name__ == "__main__":
    main()
