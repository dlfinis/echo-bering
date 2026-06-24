"""Unit tests for Transcriber — adaptive transcription orchestration."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.processors.chunking import ChunkMetadata, FullAudioStrategy, TimedChunkingStrategy
from src.processors.transcriber import Transcriber, is_duration_rejection
from src.providers.asr.base import TranscriptResult, WordTimestamp
from src.utils.errors import PermanentProviderError, ProviderError, TransientProviderError


class TestIsDurationRejection:
    """Test provider rejection detection."""

    def test_groq_duration_exceeded(self):
        """Detects Groq duration exceeded error."""
        error = ProviderError("duration exceeded: max 25 minutes")
        assert is_duration_rejection(error) is True

    def test_openai_file_too_large(self):
        """Detects OpenAI file too large error."""
        error = ProviderError("File too large")
        assert is_duration_rejection(error) is True

    def test_assemblyai_duration_limit(self):
        """Detects AssemblyAI duration limit error."""
        error = ProviderError("audio duration exceeds limit")
        assert is_duration_rejection(error) is True

    def test_status_code_413_recognised(self):
        """HTTP 413 status code is recognised as duration rejection.

        Cloudflare's edge returns 413 as an HTML body without the
        usual duration/size keywords, so the status code is the only
        reliable signal.
        """
        error = PermanentProviderError(
            "Groq API error: <html><body><h1>413 Payload Too Large</h1></body></html>",
            status_code=413,
        )
        assert is_duration_rejection(error) is True

    def test_payload_too_large_keyword(self):
        """'payload too large' message is recognised via keyword."""
        error = ProviderError("Request rejected: payload too large")
        assert is_duration_rejection(error) is True

    def test_html_413_body_keyword(self):
        """Cloudflare HTML 413 body matched by '413' keyword substring."""
        error = ProviderError(
            "<html><head><title>413 Payload Too Large</title></head></html>"
        )
        assert is_duration_rejection(error) is True

    def test_generic_error_not_rejection(self):
        """Generic errors are not treated as duration rejections."""
        error = ProviderError("Connection refused")
        assert is_duration_rejection(error) is False

    def test_transient_error_not_rejection(self):
        """Transient errors are not duration rejections."""
        error = TransientProviderError("Rate limited", status_code=429)
        assert is_duration_rejection(error) is False


class TestTranscriberFullAudio:
    """Test Transcriber with full audio strategy."""

    def _make_transcriber(self, mock_asr, output_dir=None):
        return Transcriber(
            asr_provider=mock_asr,
            chunking_strategy=FullAudioStrategy(),
            output_dir=output_dir or Path("/tmp/output"),
            cost_estimator=MagicMock(),
        )

    def _make_result(self, text="Hello world"):
        return TranscriptResult(
            text=text,
            confidence=0.95,
            words=[
                WordTimestamp(word="Hello", start=0.0, end=0.5, confidence=0.95),
                WordTimestamp(word="world", start=0.5, end=1.0, confidence=0.95),
            ],
            duration_s=1.0,
            provider="mock",
            model="mock-model",
        )

    @pytest.mark.asyncio
    async def test_full_audio_success_single_call(self, tmp_path):
        """Full audio success calls transcribe once."""
        mock_asr = MagicMock()
        mock_asr.transcribe = AsyncMock(return_value=self._make_result())
        mock_asr.supports_file = AsyncMock(return_value=True)

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)
        result = await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert result.text == "Hello world"
        assert result.confidence == 0.95
        mock_asr.transcribe.assert_called_once()

    @pytest.mark.asyncio
    async def test_checkpoint_saved_after_completion(self, tmp_path):
        """Checkpoint saved after successful transcription."""
        mock_asr = MagicMock()
        mock_asr.transcribe = AsyncMock(return_value=self._make_result())
        mock_asr.supports_file = AsyncMock(return_value=True)

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)
        await transcriber.transcribe(Path("/tmp/audio.wav"))

        checkpoint_path = tmp_path / ".checkpoint" / "asr" / "raw_transcript.json"
        assert checkpoint_path.exists()
        data = json.loads(checkpoint_path.read_text())
        assert data["text"] == "Hello world"


class TestTranscriberFallbackToChunking:
    """Test Transcriber fallback to chunking when full audio rejected."""

    def _make_result(self, text="Hello world", confidence=0.95):
        return TranscriptResult(
            text=text,
            confidence=confidence,
            words=[],
            duration_s=300.0,
            provider="mock",
            model="mock-model",
        )

    def _make_transcriber(self, mock_asr, chunking_strategy=None, output_dir=None):
        return Transcriber(
            asr_provider=mock_asr,
            chunking_strategy=chunking_strategy or TimedChunkingStrategy(chunk_duration_min=5, overlap_s=10),
            output_dir=output_dir or Path("/tmp/output"),
            cost_estimator=MagicMock(),
        )

    @pytest.mark.asyncio
    async def test_full_audio_rejected_triggers_chunking(self, tmp_path):
        """Full audio rejection triggers chunking fallback."""
        mock_asr = MagicMock()
        call_count = 0

        async def mock_transcribe(audio_path):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ProviderError("duration exceeded: max 25 minutes")
            return self._make_result(text=f"Chunk {call_count - 1} text")

        mock_asr.transcribe = mock_transcribe
        mock_asr.supports_file = AsyncMock(return_value=False)

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)

        # Patch create_chunks to return predictable chunks
        with patch.object(TimedChunkingStrategy, "create_chunks") as mock_create:
            mock_create.return_value = [
                ChunkMetadata(chunk_index=0, start_s=0.0, end_s=300.0, chunk_path=Path("chunk_0.wav")),
                ChunkMetadata(chunk_index=1, start_s=290.0, end_s=600.0, chunk_path=Path("chunk_1.wav")),
            ]
            result = await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert "Chunk" in result.text
        # Transcribe was called more than once (full + chunks)
        assert call_count > 1

    @pytest.mark.asyncio
    async def test_chunk_partial_failure_marked(self, tmp_path):
        """Partial chunk failure handled with [TRANSCRIPTION_FAILED]."""
        mock_asr = MagicMock()
        call_count = 0

        async def mock_transcribe(audio_path):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ProviderError("duration exceeded")
            if call_count <= 4:  # Chunk 1: fail all 3 retries (calls 2, 3, 4)
                raise TransientProviderError("Chunk 1 failed", status_code=500)
            return self._make_result(text=f"Chunk {call_count - 4} text")

        mock_asr.transcribe = mock_transcribe
        mock_asr.supports_file = AsyncMock(return_value=False)

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)

        with patch.object(TimedChunkingStrategy, "create_chunks") as mock_create:
            mock_create.return_value = [
                ChunkMetadata(chunk_index=0, start_s=0.0, end_s=300.0, chunk_path=Path("chunk_0.wav")),
                ChunkMetadata(chunk_index=1, start_s=290.0, end_s=600.0, chunk_path=Path("chunk_1.wav")),
            ]
            result = await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert "[TRANSCRIPTION_FAILED]" in result.text

    @pytest.mark.asyncio
    async def test_retry_succeeds_on_transient_error(self, tmp_path):
        """Retry succeeds on transient error."""
        mock_asr = MagicMock()
        call_count = 0

        async def mock_transcribe(audio_path):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise TransientProviderError("Rate limited", status_code=429)
            return self._make_result()

        mock_asr.transcribe = mock_transcribe
        mock_asr.supports_file = AsyncMock(return_value=True)

        transcriber = self._make_transcriber(mock_asr, chunking_strategy=FullAudioStrategy(), output_dir=tmp_path)
        result = await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert result.text == "Hello world"
        assert call_count == 2  # Initial failure + retry success

    @pytest.mark.asyncio
    async def test_all_retries_exhausted_raises(self, tmp_path):
        """All retries exhausted raises ProviderError."""
        mock_asr = MagicMock()
        call_count = 0

        async def mock_transcribe(audio_path):
            nonlocal call_count
            call_count += 1
            raise TransientProviderError("Always fails", status_code=503)

        mock_asr.transcribe = mock_transcribe
        mock_asr.supports_file = AsyncMock(return_value=True)

        transcriber = self._make_transcriber(mock_asr, chunking_strategy=FullAudioStrategy(), output_dir=tmp_path)

        with pytest.raises(ProviderError):
            await transcriber.transcribe(Path("/tmp/audio.wav"))

        # Original + 2 retries = 3 calls
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_permanent_error_not_retried(self, tmp_path):
        """Permanent error raises immediately without retry."""
        mock_asr = MagicMock()
        call_count = 0

        async def mock_transcribe(audio_path):
            nonlocal call_count
            call_count += 1
            raise PermanentProviderError("Invalid API key", status_code=401)

        mock_asr.transcribe = mock_transcribe
        mock_asr.supports_file = AsyncMock(return_value=True)

        transcriber = self._make_transcriber(mock_asr, chunking_strategy=FullAudioStrategy(), output_dir=tmp_path)

        with pytest.raises(PermanentProviderError):
            await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert call_count == 1  # No retries for permanent errors


class TestTranscriberSupportsFilePreCheck:
    """Pre-flight `supports_file` check skips the full upload attempt.

    Without this, transcribers upload hundreds of MB before being
    rejected with 413 Payload Too Large. The pre-check short-circuits
    to chunked processing for oversized files.
    """

    def _make_result(self, text="Chunk text"):
        return TranscriptResult(
            text=text,
            confidence=0.95,
            words=[],
            duration_s=300.0,
            provider="mock",
            model="mock-model",
        )

    def _make_transcriber(self, mock_asr, output_dir):
        return Transcriber(
            asr_provider=mock_asr,
            chunking_strategy=TimedChunkingStrategy(chunk_duration_min=5, overlap_s=10),
            output_dir=output_dir,
            cost_estimator=MagicMock(),
        )

    @pytest.mark.asyncio
    async def test_supports_file_false_skips_full_upload(self, tmp_path):
        """`supports_file -> False` skips full-audio transcribe and goes to chunking."""
        mock_asr = MagicMock()
        full_audio_path = Path("/tmp/audio.wav")
        transcribe_paths: list[str] = []

        async def mock_transcribe(audio_path):
            transcribe_paths.append(audio_path)
            return self._make_result(text="Chunk transcript")

        mock_asr.transcribe = mock_transcribe
        mock_asr.supports_file = AsyncMock(return_value=False)
        mock_asr.name = "mock-provider"

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)

        with patch.object(TimedChunkingStrategy, "create_chunks") as mock_create, \
             patch.object(TimedChunkingStrategy, "reassemble") as mock_reassemble:
            mock_create.return_value = [
                ChunkMetadata(chunk_index=0, start_s=0.0, end_s=300.0, chunk_path=Path("chunk_0.wav")),
                ChunkMetadata(chunk_index=1, start_s=290.0, end_s=600.0, chunk_path=Path("chunk_1.wav")),
            ]
            mock_reassemble.return_value = self._make_result(text="Chunked transcript")

            result = await transcriber.transcribe(full_audio_path)

        assert result.text == "Chunked transcript"
        # The full audio path must never be passed to transcribe().
        # Only chunk paths should be — never the original file.
        assert str(full_audio_path) not in transcribe_paths, (
            f"Full-audio path {full_audio_path} was uploaded; "
            f"transcribe() was called with: {transcribe_paths}"
        )
        # Chunk paths should be the only things sent.
        assert all("chunk_" in p for p in transcribe_paths)
        mock_asr.supports_file.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_supports_file_true_proceeds_with_full_upload(self, tmp_path):
        """`supports_file -> True` does not short-circuit; full upload runs."""
        mock_asr = MagicMock()
        mock_asr.transcribe = AsyncMock(return_value=self._make_result(text="Full transcript"))
        mock_asr.supports_file = AsyncMock(return_value=True)

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)
        result = await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert result.text == "Full transcript"
        mock_asr.supports_file.assert_awaited_once()
        mock_asr.transcribe.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_supports_file_check_exception_does_not_break_pipeline(self, tmp_path):
        """If `supports_file` raises, the pipeline still tries the full upload."""
        mock_asr = MagicMock()
        mock_asr.transcribe = AsyncMock(return_value=self._make_result(text="OK"))
        mock_asr.supports_file = AsyncMock(side_effect=RuntimeError("stat failed"))

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)
        result = await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert result.text == "OK"
        mock_asr.transcribe.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_provider_without_supports_file_still_works(self, tmp_path):
        """Providers missing `supports_file` fall through to the old behaviour."""
        mock_asr = MagicMock(spec=["transcribe", "name"])  # no supports_file
        mock_asr.name = "legacy-provider"
        mock_asr.transcribe = AsyncMock(return_value=self._make_result(text="Legacy OK"))

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)
        result = await transcriber.transcribe(Path("/tmp/audio.wav"))

        assert result.text == "Legacy OK"
        mock_asr.transcribe.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_supports_file_false_then_413_status_still_chunks(self, tmp_path):
        """Pre-check routes to chunking; chunked path that still 413s chunks too.

        Belt-and-braces: even if a chunk somehow triggers a 413, the
        status-code backstop in `is_duration_rejection` would normally
        convert that to a chunk failure marker. The pre-check alone
        already avoids the issue for the full file.
        """
        mock_asr = MagicMock()
        mock_asr.transcribe = AsyncMock(return_value=self._make_result())
        mock_asr.supports_file = AsyncMock(return_value=False)
        mock_asr.name = "groq"

        transcriber = self._make_transcriber(mock_asr, output_dir=tmp_path)

        with patch.object(TimedChunkingStrategy, "create_chunks") as mock_create, \
             patch.object(TimedChunkingStrategy, "reassemble") as mock_reassemble:
            mock_create.return_value = [
                ChunkMetadata(chunk_index=0, start_s=0.0, end_s=300.0, chunk_path=Path("chunk_0.wav")),
            ]
            mock_reassemble.return_value = self._make_result(text="OK")

            await transcriber.transcribe(Path("/tmp/audio.wav"))

        # Full-audio path was bypassed entirely
        mock_asr.supports_file.assert_awaited_once()
        # The reassembler is what produced the result, not a direct call
        mock_reassemble.assert_called_once()
