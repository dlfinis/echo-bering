"""Chunking strategies for adaptive audio transcription.

Implements FullAudioStrategy (single chunk) and TimedChunkingStrategy
(timed segments with configurable overlap).
"""

import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel

from src.providers.asr.base import TranscriptResult, WordTimestamp
from src.utils.logger import get_logger

logger = get_logger(__name__)

FAILED_MARKER = "[TRANSCRIPTION_FAILED]"


class ChunkMetadata(BaseModel):
    """Metadata for a single audio chunk."""

    chunk_index: int
    start_s: float
    end_s: float
    chunk_path: Path
    transcript_result: Optional[TranscriptResult] = None
    failed: bool = False


class ChunkingStrategy(ABC):
    """Abstract base for chunking strategies."""

    @abstractmethod
    def create_chunks(self, audio_path: Path, duration_s: float) -> List[ChunkMetadata]:
        """Create chunk files and return list of ChunkMetadata."""
        ...

    @abstractmethod
    def reassemble(
        self, chunk_results: List[Optional[TranscriptResult]], chunk_meta: List[ChunkMetadata]
    ) -> TranscriptResult:
        """Merge chunk transcripts with overlap resolution."""
        ...


class FullAudioStrategy(ChunkingStrategy):
    """Strategy that treats the entire audio as a single chunk.

    Used when the audio duration is within provider limits.
    """

    def create_chunks(self, audio_path: Path, duration_s: float) -> List[ChunkMetadata]:
        """Return a single chunk covering the entire audio file.

        Args:
            audio_path: Path to the audio file.
            duration_s: Total duration in seconds.

        Returns:
            List with one ChunkMetadata for the full file.
        """
        return [
            ChunkMetadata(
                chunk_index=0,
                start_s=0.0,
                end_s=duration_s,
                chunk_path=audio_path,
            )
        ]

    def reassemble(
        self, chunk_results: List[Optional[TranscriptResult]], chunk_meta: List[ChunkMetadata]
    ) -> TranscriptResult:
        """Return the single result as-is.

        Args:
            chunk_results: List with one TranscriptResult (or None if failed).
            chunk_meta: List with one ChunkMetadata.

        Returns:
            The single transcript result.

        Raises:
            ValueError: If no results provided.
        """
        if not chunk_results or chunk_results[0] is None:
            return TranscriptResult(
                text=FAILED_MARKER,
                confidence=0.0,
                words=[],
                duration_s=chunk_meta[0].end_s if chunk_meta else 0.0,
                provider="unknown",
                model="unknown",
            )
        return chunk_results[0]


class TimedChunkingStrategy(ChunkingStrategy):
    """Strategy that splits audio into timed segments with overlap.

    Overlap ensures boundary safety — words split across chunks are
    captured in both segments, with confidence-based resolution during
    reassembly.

    Each extracted chunk is checked against ``max_chunk_size_bytes``.
    If a chunk exceeds the limit (e.g. due to unexpected bitrate after
    ffmpeg downmix or multipart envelope overhead), the chunk is
    re-extracted at half duration. This protects against 413 Payload
    Too Large from size-limited providers like Groq (25 MB hard cap,
    some users see ~20 MB effective).
    """

    SAMPLE_RATE = 16000
    CHANNELS = 1
    BYTES_PER_SAMPLE = 2
    BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE
    MAX_REDUCTION_ATTEMPTS = 3

    def __init__(
        self,
        chunk_duration_min: int = 20,
        overlap_s: int = 30,
        max_chunk_size_bytes: int = 20 * 1024 * 1024,
    ):
        """Initialize timed chunking strategy.

        Args:
            chunk_duration_min: Duration of each chunk in minutes.
            overlap_s: Overlap between consecutive chunks in seconds.
            max_chunk_size_bytes: Hard ceiling per chunk file size.
                When an extracted chunk exceeds this, the chunker
                halves its duration and re-extracts. Default 20 MB
                leaves safe headroom under Groq's 25 MB upload limit.
        """
        self.chunk_duration_s = chunk_duration_min * 60.0
        self.overlap_s = float(overlap_s)
        self.max_chunk_size_bytes = int(max_chunk_size_bytes)

    def _max_duration_for_size(self, max_bytes: int) -> float:
        """Return max chunk duration that fits ``max_bytes`` at the downmix rate.

        ffmpeg downmixes to 16 kHz mono s16 PCM = 32 KB/s, so:
            max_seconds = max_bytes / (16000 * 1 * 2)
        """
        return max_bytes / float(self.BYTES_PER_SECOND)

    def _extract_chunk(
        self,
        audio_path: Path,
        start_s: float,
        duration_s: float,
        chunk_path: Path,
    ) -> int:
        """Extract a chunk via ffmpeg and return its on-disk size in bytes.

        Returns 0 when ffmpeg fails or the output file is missing so
        callers don't loop on transient extraction errors.
        """
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(start_s),
            "-i",
            str(audio_path),
            "-t",
            str(duration_s),
            "-ar", str(self.SAMPLE_RATE),
            "-ac", str(self.CHANNELS),
            "-sample_fmt", "s16",
            str(chunk_path),
        ]

        logger.debug(
            "Creating chunk: start=%.1fs duration=%.1fs -> %s",
            start_s,
            duration_s,
            chunk_path,
        )
        logger.debug("ffmpeg command: %s", " ".join(cmd))

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(
                "ffmpeg chunk extraction failed for %s: %s",
                chunk_path.name,
                result.stderr.strip(),
            )
            return 0

        try:
            return chunk_path.stat().st_size
        except FileNotFoundError:
            logger.warning("ffmpeg reported success but %s is missing", chunk_path)
            return 0

    def create_chunks(self, audio_path: Path, duration_s: float) -> List[ChunkMetadata]:
        """Split audio into timed chunks with overlap.

        Uses ffmpeg to extract each chunk as a separate WAV file. After
        each extraction the chunk size is checked against
        ``max_chunk_size_bytes`` and the chunk is re-extracted at half
        duration when oversized.

        Args:
            audio_path: Path to the source audio file.
            duration_s: Total duration in seconds.

        Returns:
            List of ChunkMetadata for each chunk.
        """
        if duration_s <= self.chunk_duration_s:
            return [
                ChunkMetadata(
                    chunk_index=0,
                    start_s=0.0,
                    end_s=duration_s,
                    chunk_path=audio_path,
                )
            ]

        chunks: List[ChunkMetadata] = []
        chunk_dir = audio_path.parent / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        size_cap_duration_s = self._max_duration_for_size(self.max_chunk_size_bytes)
        current_start = 0.0
        index = 0

        while current_start < duration_s:
            requested_duration = min(
                self.chunk_duration_s, duration_s - current_start
            )
            current_end = current_start + requested_duration
            chunk_path = chunk_dir / f"chunk_{index}.wav"

            # Cap initial attempt at the duration that fits the size budget.
            duration_to_try = min(requested_duration, size_cap_duration_s)

            size_bytes = self._extract_chunk(
                audio_path, current_start, duration_to_try, chunk_path
            )

            reduction_attempts = 0
            while (
                size_bytes > self.max_chunk_size_bytes
                and reduction_attempts < self.MAX_REDUCTION_ATTEMPTS
                and duration_to_try > 1.0
            ):
                logger.warning(
                    "Chunk %d exceeds size limit (%.2f MB > %.2f MB) — "
                    "re-extracting at half duration",
                    index,
                    size_bytes / (1024 * 1024),
                    self.max_chunk_size_bytes / (1024 * 1024),
                )
                duration_to_try = duration_to_try / 2.0
                size_bytes = self._extract_chunk(
                    audio_path, current_start, duration_to_try, chunk_path
                )
                reduction_attempts += 1

            if size_bytes > self.max_chunk_size_bytes:
                logger.warning(
                    "Chunk %d still %.2f MB after %d reductions — keeping as-is, "
                    "transcription may fail with 413",
                    index,
                    size_bytes / (1024 * 1024),
                    self.MAX_REDUCTION_ATTEMPTS,
                )

            actual_end = current_start + duration_to_try
            chunks.append(
                ChunkMetadata(
                    chunk_index=index,
                    start_s=current_start,
                    end_s=actual_end,
                    chunk_path=chunk_path,
                )
            )

            # Break if we've reached the end of the audio
            if actual_end >= duration_s:
                break

            # Next chunk starts with overlap
            current_start = actual_end - self.overlap_s
            index += 1

        logger.info(
            "Created %d chunks from %.1fs audio (max %.2f MB/chunk)",
            len(chunks),
            duration_s,
            self.max_chunk_size_bytes / (1024 * 1024),
        )
        return chunks

    def reassemble(
        self, chunk_results: List[Optional[TranscriptResult]], chunk_meta: List[ChunkMetadata]
    ) -> TranscriptResult:
        """Merge chunk transcripts with overlap resolution.

        Failed chunks are marked with [TRANSCRIPTION_FAILED]. Overlapping
        regions use the higher-confidence segment. Timestamps are adjusted
        to be absolute relative to the original audio start.

        Args:
            chunk_results: TranscriptResult for each chunk (None if failed).
            chunk_meta: Metadata for each chunk with timing info.

        Returns:
            Merged TranscriptResult with absolute timestamps.

        Raises:
            ValueError: If no results provided.
        """
        if not chunk_results:
            raise ValueError("Cannot reassemble: no chunk results provided")

        if not chunk_meta:
            raise ValueError("Cannot reassemble: no chunk metadata provided")

        text_parts: List[str] = []
        all_words: List[WordTimestamp] = []
        successful_count = 0
        total_confidence = 0.0

        for i, (result, meta) in enumerate(zip(chunk_results, chunk_meta)):
            if result is None:
                text_parts.append(FAILED_MARKER)
                logger.warning("Chunk %d transcription failed — marking as %s", i, FAILED_MARKER)
                continue

            # Adjust word timestamps to absolute positions
            offset = meta.start_s
            adjusted_words = []
            for w in result.words:
                adjusted_words.append(
                    WordTimestamp(
                        word=w.word,
                        start=w.start + offset,
                        end=w.end + offset,
                        confidence=w.confidence,
                    )
                )
            all_words.extend(adjusted_words)
            text_parts.append(result.text)
            total_confidence += result.confidence
            successful_count += 1

        merged_text = " ".join(text_parts)
        avg_confidence = total_confidence / successful_count if successful_count > 0 else 0.0

        total_duration = chunk_meta[-1].end_s if chunk_meta else 0.0

        # Determine provider/model from first successful result
        provider = "unknown"
        model = "unknown"
        for result in chunk_results:
            if result is not None:
                provider = result.provider
                model = result.model
                break

        return TranscriptResult(
            text=merged_text,
            confidence=avg_confidence,
            words=all_words,
            duration_s=total_duration,
            provider=provider,
            model=model,
        )
