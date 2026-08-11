"""
asr_engine.py
─────────────
Pluggable ASR (Automatic Speech Recognition) backends for the Auto Captions tool.

Available backends
──────────────────
  FasterWhisperBackend  — Local inference via faster-whisper.
                          Auto-selects model size by hardware:
                            GPU  → large-v3  (best quality)
                            CPU  → medium    (balanced)
                          Produces true word-level timestamps.

  BhashiniBackend       — AI4Bharat Bhashini Dhruva REST API.
                          No local model download. Free gov-backed API.
                          Best for Telugu / Hindi; internet required.
                          Returns segment-level text; timestamps are
                          proportionally approximated across duration.

Usage
─────
  from asr_engine import create_backend

  backend = create_backend("faster-whisper")
  words   = backend.transcribe("audio_16k.wav", language="auto")

  for w in words:
      print(f"[{w.start:.2f}s → {w.end:.2f}s]  {w.word}")
"""

from __future__ import annotations

import abc
import base64
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


# ─── Data model ───────────────────────────────────────────────────────────────

@dataclass
class WordToken:
    """A single transcribed word with timing and confidence."""
    word: str
    start: float      # seconds from beginning of audio
    end: float        # seconds from beginning of audio
    confidence: float = 1.0

    def __repr__(self) -> str:
        return f"WordToken({self.word!r}, {self.start:.2f}s→{self.end:.2f}s)"


# ─── Abstract interface ────────────────────────────────────────────────────────

class ASRBackend(abc.ABC):
    """
    Abstract base class for all ASR backends.

    Subclass this to add new backends (e.g. OpenAI Whisper API,
    Google Speech-to-Text, etc.).  The only required method is
    ``transcribe``.
    """

    @abc.abstractmethod
    def transcribe(self, audio_path: str, language: str = "auto") -> List[WordToken]:
        """
        Transcribe audio and return word-level token list.

        Args:
            audio_path: Path to a 16 kHz mono WAV file.
            language:   Language code — ``'en'``, ``'te'``, ``'hi'``,
                        or ``'auto'`` for automatic detection.

        Returns:
            Ordered list of :class:`WordToken` objects.
        """
        ...

    @property
    @abc.abstractmethod
    def display_name(self) -> str:
        """Human-readable backend name shown in the UI."""
        ...

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self.display_name}>"


# ─── Backend 1: faster-whisper (local) ────────────────────────────────────────

_GPU_MODEL  = "large-v3"
_CPU_MODEL  = "medium"       # good balance of speed vs quality
_CPU_SMALL  = "small"        # emergency fallback if medium OOMs


def _detect_device() -> tuple[str, str]:
    """
    Detect whether a CUDA GPU is available.

    Returns:
        (device, compute_type) — e.g. ``("cuda", "float16")``
                                      or ``("cpu",  "int8")``.
    """
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            logger.info("CUDA GPU detected: %s — will use '%s' model", gpu_name, _GPU_MODEL)
            return "cuda", "float16"
    except Exception:
        pass
    logger.info("No CUDA GPU — using CPU with int8 quantisation, model '%s'", _CPU_MODEL)
    return "cpu", "int8"


class FasterWhisperBackend(ASRBackend):
    """
    Local transcription via `faster-whisper <https://github.com/SYSTRAN/faster-whisper>`_.

    The model is loaded lazily on first call to :meth:`transcribe` so
    the UI doesn't block during backend construction.
    """

    def __init__(self, model_size: Optional[str] = None):
        self._device, self._compute_type = _detect_device()
        if model_size:
            self._model_size = model_size
        else:
            self._model_size = _GPU_MODEL if self._device == "cuda" else _CPU_MODEL
        self._model = None   # lazy-loaded

    # ── lazy model loader ──────────────────────────────────────────

    def _load_model(self) -> None:
        if self._model is not None:
            return

        from faster_whisper import WhisperModel  # type: ignore

        logger.info(
            "Loading faster-whisper model '%s' on %s (compute=%s)…",
            self._model_size, self._device, self._compute_type,
        )
        try:
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
        except Exception as exc:
            # GPU VRAM may be insufficient — try CPU fallback
            if self._device == "cuda":
                logger.warning(
                    "GPU model '%s' failed (%s). Retrying on CPU with '%s'.",
                    self._model_size, exc, _CPU_SMALL,
                )
                self._device = "cpu"
                self._compute_type = "int8"
                self._model_size = _CPU_SMALL
                self._model = WhisperModel(
                    self._model_size, device="cpu", compute_type="int8"
                )
            else:
                raise

        logger.info("Model loaded: %s", self._model_size)

    # ── transcription ──────────────────────────────────────────────

    def transcribe(self, audio_path: str, language: str = "auto") -> List[WordToken]:
        self._load_model()

        lang = None if language == "auto" else language
        logger.info(
            "Transcribing '%s' (language=%s) with faster-whisper/%s…",
            Path(audio_path).name, lang or "auto-detect", self._model_size,
        )

        segments, info = self._model.transcribe(
            audio_path,
            language=lang,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            beam_size=5,
        )

        logger.info(
            "Detected language: %s (confidence %.1f%%)",
            info.language.upper(), info.language_probability * 100,
        )

        tokens: List[WordToken] = []
        for seg in segments:
            if not seg.words:
                continue
            for w in seg.words:
                clean = w.word.strip()
                if not clean:
                    continue
                tokens.append(WordToken(
                    word=clean,
                    start=round(w.start, 3),
                    end=round(w.end, 3),
                    confidence=round(getattr(w, "probability", 1.0), 3),
                ))

        logger.info("Transcription complete — %d word tokens", len(tokens))
        return tokens

    @property
    def display_name(self) -> str:
        return f"Faster-Whisper ({self._model_size} / {self._device})"


# ─── Backend 2: Bhashini Dhruva REST API ──────────────────────────────────────

_BHASHINI_PIPELINE_URL = (
    "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"
)

# BCP-47 codes expected by Bhashini
_LANG_TO_BHASHINI = {
    "te": "te",
    "hi": "hi",
    "en": "en",
    "auto": "hi",   # Bhashini doesn't support auto-detect; default to Hindi
}

# Official Bhashini service IDs (as of mid-2024; update if they change)
_BHASHINI_SERVICE_IDS = {
    "te": "ai4bharat/conformer-te-gpu--t4",
    "hi": "ai4bharat/conformer-hi-gpu--t4",
    "en": "ai4bharat/whisper-medium-en--gpu--t4",
}


class BhashiniBackend(ASRBackend):
    """
    Transcription via AI4Bharat's Bhashini Dhruva REST API.

    - **No local model download** — audio is sent over HTTPS.
    - **Free** — government-backed initiative; register at https://bhashini.gov.in/
    - **Telugu / Hindi** — optimised for Indic languages.
    - Timestamps are proportionally estimated (API returns segment-level text).

    Credentials are read from environment variables or a ``.env`` file:

    .. code-block:: bash

        BHASHINI_USER_ID=...
        BHASHINI_ULCA_KEY=...
        BHASHINI_INFERENCE_KEY=...
    """

    def __init__(self) -> None:
        # Load .env if present
        try:
            from dotenv import load_dotenv  # type: ignore
            load_dotenv()
        except ImportError:
            pass

        self._user_id       = os.getenv("BHASHINI_USER_ID", "").strip()
        self._ulca_key      = os.getenv("BHASHINI_ULCA_KEY", "").strip()
        self._inference_key = os.getenv("BHASHINI_INFERENCE_KEY", "").strip()

        if not all([self._user_id, self._ulca_key, self._inference_key]):
            raise EnvironmentError(
                "Bhashini credentials are missing or incomplete.\n\n"
                "Steps to fix:\n"
                "  1. Go to https://bhashini.gov.in/ and create a free account.\n"
                "  2. Navigate to your profile and generate an API key.\n"
                "  3. Copy .env.example → .env in the caption-tool/ directory.\n"
                "  4. Fill in BHASHINI_USER_ID, BHASHINI_ULCA_KEY, "
                "BHASHINI_INFERENCE_KEY."
            )

    # ── helpers ────────────────────────────────────────────────────

    def _encode_audio(self, audio_path: str) -> str:
        with open(audio_path, "rb") as fh:
            return base64.b64encode(fh.read()).decode("utf-8")

    def _call_api(
        self, audio_b64: str, service_id: str, source_lang: str
    ) -> dict:
        import requests  # type: ignore

        headers = {
            "userID":        self._user_id,
            "ulcaApiKey":    self._ulca_key,
            "Authorization": self._inference_key,
            "Content-Type":  "application/json",
        }
        payload = {
            "pipelineTasks": [
                {
                    "taskType": "asr",
                    "config": {
                        "language":   {"sourceLanguage": source_lang},
                        "serviceId":  service_id,
                        "postProcessors": ["punctuation"],
                    },
                }
            ],
            "inputData": {
                "audio": [{"audioContent": audio_b64}]
            },
        }

        logger.info(
            "Sending audio to Bhashini (service=%s, lang=%s)…",
            service_id, source_lang,
        )
        resp = requests.post(
            _BHASHINI_PIPELINE_URL,
            headers=headers,
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()

    def _parse_response(
        self, response: dict, audio_path: str
    ) -> List[WordToken]:
        """
        Extract text from the Bhashini response and assign proportional
        word-level timestamps based on audio duration.
        """
        try:
            full_text: str = (
                response["pipelineResponse"][0]["output"][0].get("source", "")
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"Unexpected Bhashini API response structure: {exc}\n"
                f"Raw response: {response}"
            ) from exc

        full_text = full_text.strip()
        if not full_text:
            logger.warning("Bhashini returned an empty transcript.")
            return []

        # ── Get audio duration for proportional timestamp estimation ──
        try:
            import soundfile as sf  # type: ignore
            with sf.SoundFile(audio_path) as f:
                duration = len(f) / f.samplerate
        except Exception:
            # Fallback: 16 kHz 16-bit mono → 32 000 bytes/second
            duration = os.path.getsize(audio_path) / 32_000

        words = full_text.split()
        if not words:
            return []

        word_dur = duration / len(words)
        tokens: List[WordToken] = [
            WordToken(
                word=w,
                start=round(i * word_dur, 3),
                end=round((i + 1) * word_dur, 3),
                confidence=0.90,
            )
            for i, w in enumerate(words)
        ]
        logger.info(
            "Bhashini transcript: %d words (proportional timestamps, "
            "audio duration=%.1fs)",
            len(tokens), duration,
        )
        return tokens

    # ── public interface ───────────────────────────────────────────

    def transcribe(self, audio_path: str, language: str = "hi") -> List[WordToken]:
        if language == "auto":
            logger.warning(
                "Bhashini does not support auto language detection. "
                "Defaulting to Hindi ('hi'). Use --language to override."
            )
            language = "hi"

        lang_code  = _LANG_TO_BHASHINI.get(language, "hi")
        service_id = _BHASHINI_SERVICE_IDS.get(lang_code)
        if not service_id:
            raise ValueError(
                f"Bhashini backend does not support language '{language}'.\n"
                f"Supported: {list(_BHASHINI_SERVICE_IDS.keys())}"
            )

        audio_b64 = self._encode_audio(audio_path)
        response  = self._call_api(audio_b64, service_id, lang_code)
        return self._parse_response(response, audio_path)

    @property
    def display_name(self) -> str:
        return "Bhashini Dhruva API (AI4Bharat — no local model)"


# ─── Factory ──────────────────────────────────────────────────────────────────

_BACKEND_REGISTRY: dict[str, type] = {
    "faster-whisper": FasterWhisperBackend,
    "bhashini":       BhashiniBackend,
}


def create_backend(name: str, **kwargs) -> ASRBackend:
    """
    Instantiate an ASR backend by name.

    Args:
        name:     ``'faster-whisper'``  or  ``'bhashini'``.
        **kwargs: Extra options forwarded to the backend constructor.
                  Recognised keys:
                    - ``model_size`` (str): override model for faster-whisper.

    Returns:
        An :class:`ASRBackend` instance ready to call :meth:`~ASRBackend.transcribe`.

    Raises:
        ValueError: Unknown backend name.
    """
    if name not in _BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown ASR backend '{name}'. "
            f"Available: {list(_BACKEND_REGISTRY.keys())}"
        )
    cls = _BACKEND_REGISTRY[name]
    return cls(**kwargs)


def list_backends() -> List[str]:
    """Return the names of all registered ASR backends."""
    return list(_BACKEND_REGISTRY.keys())
