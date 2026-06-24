"""Groq ASR provider using Whisper Large v3 Turbo model."""

import asyncio
import os
from pathlib import Path
from typing import Any, Iterable

from groq import Groq, APIError, AuthenticationError, RateLimitError

from src.providers.asr.base import ASRProvider, ProviderCapabilities, TranscriptResult, WordTimestamp
from src.utils.errors import PermanentProviderError, TransientProviderError
from src.utils.logger import get_logger
from src.utils.retry import RetryPolicy

logger = get_logger(__name__)

# Groq ASR file size limit: 25 MB
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024

# Default model
DEFAULT_MODEL = "whisper-large-v3-turbo"

# Default response format: verbose_json is required to receive word/segment timestamps.
DEFAULT_RESPONSE_FORMAT = "verbose_json"

# Default timestamp granularities. Groq's Whisper endpoint only returns word-level
# timestamps when "word" is explicitly included in `timestamp_granularities` AND
# `response_format` is set to "verbose_json". Including "segment" keeps segment
# data available for the SegmentOptimizedProcessor fallback.
DEFAULT_TIMESTAMP_GRANULARITIES: list[str] = ["word", "segment"]

# Groq's verbose_json response provides word-level AND segment-level timestamps
# when `timestamp_granularities=["word", "segment"]` is requested.
GROQ_CAPABILITIES = ProviderCapabilities(
    has_word_timestamps=True,
    has_speaker_diarization=False,
    has_utterances=False,
    max_duration_s=0.0,  # No explicit limit beyond file size
)


def _word_get(word_obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a word object that may be a dict OR a model attribute.

    The Groq SDK returns `response.words` and `response.segments[].words` as
    plain Python dicts (the SDK's `Transcription` model only declares `text` and
    stores extra fields with `extra="allow"`). Be tolerant of either shape so
    that tests (which use `MagicMock`) and production data both work.
    """
    if isinstance(word_obj, dict):
        return word_obj.get(key, default)
    return getattr(word_obj, key, default)


# Sentinel for distinguishing "key not present" from "key explicitly set to None".
# MagicMock returns a new MagicMock instance for any attribute access, which is
# truthy, so a plain `or` chain can't detect "attribute missing".
_MISSING = object()


class GroqASRProvider(ASRProvider):
    """ASR provider using Groq's Whisper Large v3 Turbo endpoint.

    Supports transcription with word-level and segment-level timestamps via
    `response_format="verbose_json"` plus `timestamp_granularities=["word", "segment"]`.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        request_delay_seconds: float = 0.6,
        response_format: str = DEFAULT_RESPONSE_FORMAT,
        timestamp_granularities: list[str] | None = None,
    ):
        self._api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self._api_key:
            raise PermanentProviderError(
                "Groq API key not provided. Set GROQ_API_KEY environment variable "
                "or pass api_key to the constructor."
            )
        self._model = model
        self._response_format = response_format
        self._timestamp_granularities = (
            list(timestamp_granularities)
            if timestamp_granularities is not None
            else list(DEFAULT_TIMESTAMP_GRANULARITIES)
        )
        self._client: Groq | None = None

        # Configure retry policy with configurable delay
        base_delay = max(1.0, request_delay_seconds)  # Ensure minimum 1 second for retries
        self._retry_policy = RetryPolicy(max_retries=2, base_delay=base_delay, max_delay=10.0)

    @property
    def name(self) -> str:
        return "groq"

    @property
    def model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Groq provides basic transcription only (text + duration)."""
        return GROQ_CAPABILITIES

    def _get_client(self) -> Groq:
        """Lazy initialization of the Groq client."""
        if self._client is None:
            self._client = Groq(api_key=self._api_key)
        return self._client

    async def transcribe(self, audio_path: str) -> TranscriptResult:
        """Transcribe audio file using Groq Whisper endpoint.

        Args:
            audio_path: Path to the audio file (WAV, MP3, M4A, etc.).

        Returns:
            TranscriptResult with text, word timestamps, and metadata.

        Raises:
            TransientProviderError: Rate limit or server errors (retryable).
            PermanentProviderError: Auth errors or invalid requests (not retryable).
        """
        return await self._retry_policy.retry(self._transcribe_impl)(audio_path)

    async def _transcribe_impl(self, audio_path: str) -> TranscriptResult:
        """Internal implementation of transcription without retry logic."""
        path = Path(audio_path)
        if not path.exists():
            raise PermanentProviderError(f"Audio file not found: {audio_path}")

        client = self._get_client()

        # Build kwargs — timestamp_granularities only applies when verbose_json is used.
        create_kwargs: dict[str, Any] = {
            "file": None,  # placeholder, replaced inside the `with` block
            "model": self._model,
            "response_format": self._response_format,
            "language": "es",
        }
        if self._response_format == "verbose_json" and self._timestamp_granularities:
            create_kwargs["timestamp_granularities"] = list(self._timestamp_granularities)

        try:
            with open(path, "rb") as audio_file:
                create_kwargs["file"] = audio_file
                response = client.audio.transcriptions.create(**create_kwargs)
        except RateLimitError as e:
            raise TransientProviderError(f"Groq rate limit exceeded: {e}", status_code=429) from e
        except AuthenticationError as e:
            raise PermanentProviderError(f"Groq authentication failed: {e}", status_code=401) from e
        except APIError as e:
            status = getattr(e, "status_code", None)
            if status and 500 <= status < 600:
                raise TransientProviderError(f"Groq server error: {e}", status_code=status) from e
            raise PermanentProviderError(f"Groq API error: {e}", status_code=status) from e

        # Parse word-level timestamps. The Groq SDK returns `response.words` and
        # `response.segments[].words` as lists of dicts (not nested model instances)
        # because the SDK's `Transcription` model only declares `text`.
        words = self._extract_words(response)
        segments = self._extract_segments(response)

        return TranscriptResult(
            text=response.text,
            confidence=self._calculate_confidence(words) if words else 1.0,
            words=words,
            segments=segments,
            duration_s=self._extract_duration(response, words),
            provider=self.name,
            model=self._model,
        )

    @staticmethod
    def _extract_words(response: Any) -> list[WordTimestamp]:
        """Extract word-level timestamps from a Groq verbose_json response.

        Tries two shapes, in order:
          1. Top-level `response.words` (preferred — flat array of all words)
          2. `response.segments[].words` (fallback — Whisper-style nested shape)

        Returns an empty list if neither shape contains timing data.
        """
        top_level = getattr(response, "words", None)
        if top_level:
            words = GroqASRProvider._words_from_iterable(top_level)
            if words:
                return words

        segments = getattr(response, "segments", None)
        if segments:
            nested: list[Any] = []
            for seg in segments:
                seg_words = _word_get(seg, "words") or []
                nested.extend(seg_words)
            if nested:
                return GroqASRProvider._words_from_iterable(nested)

        return []

    @staticmethod
    def _words_from_iterable(raw_words: Iterable[Any]) -> list[WordTimestamp]:
        """Convert raw word dicts/objects into WordTimestamp instances.

        Tolerates both dict-shaped data (production Groq SDK) and
        attribute-shaped mocks (test fixtures).
        """
        out: list[WordTimestamp] = []
        for w in raw_words:
            word_text = _word_get(w, "word", "")
            start = _word_get(w, "start", 0.0)
            end = _word_get(w, "end", 0.0)
            if word_text is None or start is None or end is None:
                continue

            # Confidence: Groq uses "probability"; legacy callers / tests may
            # set "confidence". Use a sentinel so MagicMock-style objects
            # (which return truthy values for any attribute access) do not
            # hijack the lookup.
            confidence = 1.0
            for key in ("probability", "confidence"):
                val = _word_get(w, key, _MISSING)
                if val is _MISSING or val is None:
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    confidence = val
                    break
                # MagicMock and friends: skip and try the next key.

            try:
                out.append(
                    WordTimestamp(
                        word=str(word_text),
                        start=float(start),
                        end=float(end),
                        confidence=float(confidence),
                    )
                )
            except (TypeError, ValueError):
                # Skip malformed entries instead of failing the whole transcript.
                continue
        return out

    @staticmethod
    def _extract_segments(response: Any) -> list[dict[str, Any]]:
        """Extract segment-level timing data into plain dicts.

        Returns segments with `start`, `end`, and `text` keys when available.
        """
        raw_segments = getattr(response, "segments", None) or []
        segments: list[dict[str, Any]] = []
        for seg in raw_segments:
            seg_dict: dict[str, Any] = {}
            for key in ("id", "start", "end", "text", "speaker"):
                val = _word_get(seg, key)
                if val is not None:
                    seg_dict[key] = val
            if "start" in seg_dict and "end" in seg_dict:
                segments.append(seg_dict)
        return segments

    async def supports_file(self, audio_path: str) -> bool:
        """Check if the audio file is within Groq's size limits.

        Args:
            audio_path: Path to the audio file.

        Returns:
            True if the file exists and is under the size limit.
        """
        path = Path(audio_path)
        if not path.exists():
            return False
        return path.stat().st_size <= MAX_FILE_SIZE_BYTES

    @staticmethod
    def _calculate_confidence(words: list[WordTimestamp]) -> float:
        """Calculate average confidence from word-level scores."""
        if not words:
            return 1.0
        total = sum(w.confidence for w in words)
        return round(total / len(words), 4)

    @staticmethod
    def _extract_duration(response: Any, words: list[WordTimestamp] | None = None) -> float:
        """Extract audio duration from the response if available.

        Args:
            response: Groq transcription response (object or dict-like).
            words: Optional pre-parsed word list to use as a fallback when the
                response has no `duration` attribute.
        """
        duration = getattr(response, "duration", None)
        if duration is not None:
            try:
                return float(duration)
            except (TypeError, ValueError):
                pass

        # Fallback: use the last word's end timestamp.
        if words:
            return float(words[-1].end)

        raw_words = getattr(response, "words", None)
        if raw_words:
            last = raw_words[-1]
            last_end = _word_get(last, "end")
            if last_end is not None:
                return float(last_end)
        return 0.0
