package suitegen

// pyFixtures returns the Python source fixtures for the benchpy benchmark suite.
//
// Pre-conditions: none; the function is pure and allocates a fresh map per call.
// Post-conditions: the returned map is keyed by repository-relative path and
// holds the root .gitignore, the package init, the twelve Tier-1 stub/test
// files for t07..t12, and everything contributed by the Tier-2 and Tier-3
// hooks.
func pyFixtures() map[string]string {
	m := map[string]string{
		".gitignore": `__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
*.test
*.out
`,
		"src/benchpy/__init__.py": `"""Package surface for the benchpy benchmark toolkit.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy.
Post-conditions:
    Importing binds __version__ as a str and exposes exactly that symbol via
    __all__, so a star import adds one name to the caller namespace.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__: str = "1.0.0"
`,
		"src/benchpy/t07_normalizer.py": `"""Spoken English year and cardinal normalizer for word error rate scoring.

Pre-conditions:
    text is a decoded ASR hypothesis; never None and free of control chars.
Post-conditions:
    Returns lowercase tokens with spoken years and cardinals folded to digits.
"""

from __future__ import annotations


def normalize_wer_tokens(text: str) -> str:
    """Normalize spoken years and cardinals into digit tokens for WER alignment.

    Pre-conditions:
        text is a non-empty utterance of whitespace-separated word tokens.
    Post-conditions:
        Returns one space-joined lowercase line preserving token order so WER
        alignment can match hypotheses against digit-form references.
    """
    del text
    raise NotImplementedError("not implemented")
`,
		"tests/test_t07.py": `"""Failing test for the spoken year and cardinal WER normalizer.

Pre-conditions:
    The suite runs from the repository root with src on PYTHONPATH.
Post-conditions:
    Asserts digit folding; fails while the stub raises NotImplementedError.
"""

import unittest

from benchpy.t07_normalizer import normalize_wer_tokens


class TestNormalizeWerTokens(unittest.TestCase):
    def test_folds_year_phrase(self) -> None:
        self.assertEqual(normalize_wer_tokens("in nineteen ninety nine"), "in 1999")
`,
		"src/benchpy/t08_snac.py": `"""Frame slicer for Orpheus SNAC audio token streams.

Pre-conditions:
    tokens is the flattened codebook-major stream from the SNAC decoder and
    frame_size is the positive per-frame token count agreed with the model.
Post-conditions:
    Returns tokens partitioned into consecutive frames of frame_size entries.
"""

from __future__ import annotations


def slice_snac_frames(tokens: list[int], frame_size: int = 7) -> list[list[int]]:
    """Split a flattened SNAC token stream into fixed-width audio frames.

    Pre-conditions:
        tokens holds only non-negative codebook ids and frame_size is >= 1.
    Post-conditions:
        Returns consecutive frames in input order, each of length frame_size,
        plus a trailing partial frame only when the stream length demands it.
    """
    if frame_size < 1:
        msg = "frame_size must be >= 1"
        raise ValueError(msg)
    del tokens
    raise NotImplementedError("not implemented")
`,
		"tests/test_t08.py": `"""Failing test for the Orpheus SNAC audio token frame slicer.

Pre-conditions:
    The default frame size of 7 matches the SNAC decoder contract.
Post-conditions:
    Asserts the frame count; fails while the stub raises NotImplementedError.
"""

import unittest

from benchpy.t08_snac import slice_snac_frames


class TestSliceSnacFrames(unittest.TestCase):
    def test_partitions_into_seven_token_frames(self) -> None:
        self.assertEqual(len(slice_snac_frames(list(range(14)))), 2)
`,
		"src/benchpy/t09_ass_margins.py": `"""Safe-zone margin validator for ASS subtitles on a 1080x1920 canvas.

Pre-conditions:
    margin_l, margin_r and margin_v are Style section pixel margins of a
    1080x1920 vertical video, expressed as non-negative integers.
Post-conditions:
    Reports whether the subtitle box stays inside the broadcast safe zone.
"""

from __future__ import annotations


def validate_ass_margins(margin_l: int, margin_r: int, margin_v: int) -> bool:
    """Check that ASS text margins keep glyphs inside the 1080x1920 safe zone.

    Pre-conditions:
        All three margins are integers measured in device pixels from their
        respective frame edges.
    Post-conditions:
        Returns True only when the horizontal and vertical margins leave the
        reserved safe band intact on every side of the vertical frame.
    """
    if margin_l < 0 or margin_r < 0 or margin_v < 0:
        msg = "margins must be non-negative"
        raise ValueError(msg)
    del margin_l, margin_r, margin_v
    raise NotImplementedError("not implemented")
`,
		"tests/test_t09.py": `"""Failing test for the ASS 1080x1920 safe-zone margin validator.

Pre-conditions:
    The reference canvas is the 1080x1920 vertical preset used by the renderer.
Post-conditions:
    Asserts conservative margins pass; fails on the unfilled stub.
"""

import unittest

from benchpy.t09_ass_margins import validate_ass_margins


class TestValidateAssMargins(unittest.TestCase):
    def test_accepts_conservative_margins(self) -> None:
        self.assertTrue(validate_ass_margins(80, 80, 120))
`,
		"src/benchpy/t10_chunker.py": `"""Clause-packing sentence chunker that feeds the TTS synthesiser.

Pre-conditions:
    text is prose already stripped of markup and max_chars is the positive
    character budget of a single TTS request.
Post-conditions:
    Returns the input repartitioned into clause-aligned chunks within budget.
"""

from __future__ import annotations


def pack_tts_clauses(text: str, max_chars: int) -> list[str]:
    """Pack clauses into TTS chunks no longer than max_chars.

    Pre-conditions:
        text is non-empty prose and max_chars is >= 1 so a budget exists.
    Post-conditions:
        Returns chunks in reading order whose concatenation covers every
        non-separator character of text without exceeding max_chars.
    """
    if max_chars < 1:
        msg = "max_chars must be >= 1"
        raise ValueError(msg)
    del text
    raise NotImplementedError("not implemented")
`,
		"tests/test_t10.py": `"""Failing test for the clause-packing TTS sentence chunker.

Pre-conditions:
    The test input is plain prose holding two sentences.
Post-conditions:
    Asserts the per-chunk budget; fails while the stub raises NotImplementedError.
"""

import unittest

from benchpy.t10_chunker import pack_tts_clauses


class TestPackTtsClauses(unittest.TestCase):
    def test_respects_character_budget(self) -> None:
        self.assertTrue(all(len(c) <= 12 for c in pack_tts_clauses("Alpha beta. Gamma.", 12)))
`,
		"src/benchpy/t11_retry.py": `"""Exponential backoff retry policy with full jitter for staged retries.

Pre-conditions:
    attempt is the zero-based retry index, base_sec and max_sec are positive
    durations in seconds, and rand_unit is the unit drawn by the jitter source.
Post-conditions:
    Returns the delay in seconds to sleep before the given attempt.
"""

from __future__ import annotations


def compute_backoff_delay(attempt: int, base_sec: float, max_sec: float, rand_unit: float) -> float:
    """Compute a full-jitter exponential backoff delay in seconds.

    Pre-conditions:
        attempt >= 0, 0.0 <= rand_unit <= 1.0, and 0.0 < base_sec <= max_sec.
    Post-conditions:
        Returns a delay in [0.0, min(max_sec, base_sec * 2 ** attempt)] scaled
        by rand_unit, matching the full-jitter retry recommendation.
    """
    if attempt < 0 or base_sec <= 0.0 or max_sec < base_sec or not 0.0 <= rand_unit <= 1.0:
        msg = "retry policy parameters out of range"
        raise ValueError(msg)
    raise NotImplementedError("not implemented")
`,
		"tests/test_t11.py": `"""Failing test for the full-jitter exponential backoff policy.

Pre-conditions:
    The arguments describe a third retry with a one second base and sixty
    second ceiling.
Post-conditions:
    Asserts the bounded delay; fails while the stub raises NotImplementedError.
"""

import unittest

from benchpy.t11_retry import compute_backoff_delay


class TestComputeBackoffDelay(unittest.TestCase):
    def test_delay_stays_within_ceiling(self) -> None:
        self.assertLessEqual(compute_backoff_delay(3, 1.0, 60.0, 0.5), 8.0)
`,
		"src/benchpy/t12_manifest.py": `"""SHA-256 validator for S3 stage upload manifests.

Pre-conditions:
    entries maps each staged object key to its lowercase hex SHA-256 digest
    and payloads maps the same key set to the exact bytes staged for upload.
Post-conditions:
    Reports True only when every payload hashes to its recorded digest.
"""

from __future__ import annotations


def validate_stage_manifest(entries: dict[str, str], payloads: dict[str, bytes]) -> bool:
    """Verify staged payloads against their recorded SHA-256 manifest digests.

    Pre-conditions:
        entries and payloads share an identical key set and every digest is
        lowercase hexadecimal of length 64.
    Post-conditions:
        Returns True when all payloads hash to their manifest digests and
        False on the first mismatch, so a partial stage never uploads silently.
    """
    if entries.keys() != payloads.keys():
        msg = "manifest and payload key sets differ"
        raise ValueError(msg)
    raise NotImplementedError("not implemented")
`,
		"tests/test_t12.py": `"""Failing test for the SHA-256 S3 stage manifest validator.

Pre-conditions:
    The fixture payload is one byte string with its digest recorded.
Post-conditions:
    Asserts a consistent manifest validates; fails on the unfilled stub.
"""

import unittest

from benchpy.t12_manifest import validate_stage_manifest


class TestValidateStageManifest(unittest.TestCase):
    def test_accepts_consistent_digest(self) -> None:
        self.assertTrue(validate_stage_manifest({"a": "e9f0"}, {"a": b"stage"}))
`,
	}
	addPyTier2M17(m)
	addPyTier2M18(m)
	addPyTier2M19(m)
	addPyTier2M20(m)
	addPyTier3B26B30(m)
	return m
}

// addPyTier2M17 contributes the Tier-2 Python fixtures for milestone M17.
//
// Pre-conditions: m is a non-nil mutable map owned by the calling fixture set.
// Post-conditions: M17 fixtures are inserted under repository-relative paths;
// m is left untouched while this hook remains a stub.
func addPyTier2M17(m map[string]string) {
	m["src/benchpy/m17/__init__.py"] = `"""Benchmark package for the M17 text-to-speech milestone.

Pre-conditions:
    The package is importable from a src layout that exposes benchpy.m17.
Post-conditions:
    Importing this package re-exports the public surface of
    benchpy.m17.tts_monolith so callers can rely on short absolute
    imports and on a stable __all__ listing.
"""

from benchpy.m17.tts_monolith import (
    AudioFormatError,
    ChunkConfig,
    ChunkLimitError,
    EmptyTextError,
    PCMStats,
    TTSError,
    TextChunk,
    WAVHeader,
    build_wav_bytes,
    compute_pcm_stats,
    concatenate_pcm_with_silence,
    estimate_duration_sec,
    normalize_whitespace,
    pack_clauses,
    parse_wav_header,
    split_sentences,
    synthesize_plan_summary,
)

__all__ = [
    "AudioFormatError",
    "ChunkConfig",
    "ChunkLimitError",
    "EmptyTextError",
    "PCMStats",
    "TTSError",
    "TextChunk",
    "WAVHeader",
    "build_wav_bytes",
    "compute_pcm_stats",
    "concatenate_pcm_with_silence",
    "estimate_duration_sec",
    "normalize_whitespace",
    "pack_clauses",
    "parse_wav_header",
    "split_sentences",
    "synthesize_plan_summary",
]
`

	m["src/benchpy/m17/tts_monolith.py"] = `"""Monolithic text-to-speech helpers exercised by the M17 benchmark suite.

Pre-conditions:
    Callers supply str text and PCM sample lists whose values fit in a
    signed 16-bit integer.
Post-conditions:
    Every public helper is deterministic, allocates fresh containers and
    leaves its arguments unmodified.

The module is intentionally monolithic so the suite measures a single-file
baseline. It is organised into three logical sections so a future Tier-2
refactor can move Section A into errors.py, Section B into
chunking.py and Section C into audio.py while keeping the
__all__ re-exports declared below inside tts_monolith.py.
"""

from __future__ import annotations

import io
import math
import re
import struct
import wave
from dataclasses import dataclass
from typing import Final

__all__ = [
    "AudioFormatError",
    "ChunkConfig",
    "ChunkLimitError",
    "EmptyTextError",
    "PCMStats",
    "TTSError",
    "TextChunk",
    "WAVHeader",
    "ABBREVIATIONS",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_WORDS_PER_MINUTE",
    "MAX_CHUNKS",
    "SENTENCE_TERMINATORS",
    "SILENCE_SAMPLES_CAP_MS",
    "build_wav_bytes",
    "compute_pcm_stats",
    "concatenate_pcm_with_silence",
    "estimate_duration_sec",
    "normalize_whitespace",
    "pack_clauses",
    "parse_wav_header",
    "split_sentences",
    "synthesize_plan_summary",
]

DEFAULT_SAMPLE_RATE: Final[int] = 24000
DEFAULT_WORDS_PER_MINUTE: Final[float] = 150.0
MAX_CHUNKS: Final[int] = 256
SILENCE_SAMPLES_CAP_MS: Final[int] = 5000
SENTENCE_TERMINATORS: Final[str] = ".!?;"
INT16_MIN: Final[int] = -32768
INT16_MAX: Final[int] = 32767
ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "vs", "etc", "eg", "ie"}
)
_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\S+")


# ---------------------------------------------------------------------------
# Section A (future errors.py): the contract violation hierarchy.
# ---------------------------------------------------------------------------
class TTSError(Exception):
    """Base class for every failure raised by this module.

    Pre-conditions:
        Raised explicitly by module helpers rather than constructed by
        callers.
    Post-conditions:
        Instances carry a human readable message and inherit Exception
        semantics so one except clause can catch every module failure.
    """


class EmptyTextError(TTSError):
    """Raised when a helper receives text without usable words.

    Pre-conditions:
        The offending argument is either not a str or holds no
        non-whitespace character.
    Post-conditions:
        No partial result is produced and the caller input stays untouched.
    """


class ChunkLimitError(TTSError):
    """Raised when chunk packing violates its configured budget.

    Pre-conditions:
        A :class:ChunkConfig was rejected at construction time or a plan
        would grow past :data:MAX_CHUNKS.
    Post-conditions:
        The failed plan is discarded and no chunk list is returned.
    """


class AudioFormatError(TTSError):
    """Raised when PCM samples or WAV bytes are structurally invalid.

    Pre-conditions:
        The inspected payload is not a valid int16 PCM or RIFF WAV payload.
    Post-conditions:
        Nothing is written, no container is allocated and the inspected
        payload remains unmodified.
    """


# ---------------------------------------------------------------------------
# Section B (future chunking.py): normalization, splitting and packing.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChunkConfig:
    """Budget describing how much text may share one synthesized chunk.

    Pre-conditions:
        max_chars is strictly positive, min_chars is non-negative and
        min_chars never exceeds max_chars.
    Post-conditions:
        Instances are immutable and hashable so a plan can be cached by its
        configuration.
    """

    max_chars: int = 120
    min_chars: int = 1
    preserve_abbreviations: bool = True

    def __post_init__(self) -> None:
        """Validate the budget immediately after construction.

        Pre-conditions:
            The three fields were assigned from caller supplied values.
        Post-conditions:
            Either the instance is internally consistent or a
            :class:ChunkLimitError names the violated rule.
        """
        if self.max_chars <= 0:
            raise ChunkLimitError("max_chars must be strictly positive")
        if self.min_chars < 0:
            raise ChunkLimitError("min_chars must be non-negative")
        if self.min_chars > self.max_chars:
            raise ChunkLimitError("min_chars must not exceed max_chars")


@dataclass(frozen=True)
class TextChunk:
    """One packed unit of normalized text ready for synthesis.

    Pre-conditions:
        index is the zero-based position inside a plan and char_count
        equals len(text).
    Post-conditions:
        Instances are immutable snapshots and estimated_sec is a
        non-negative spoken duration for text.
    """

    index: int
    text: str
    char_count: int
    estimated_sec: float


def normalize_whitespace(text: str) -> str:
    """Collapse every whitespace run to one ASCII space and trim the ends.

    Pre-conditions:
        text is a str instance.
    Post-conditions:
        The result has no leading or trailing whitespace, never contains two
        consecutive spaces and keeps the original word order intact.
    """
    if not isinstance(text, str):
        raise EmptyTextError("text must be a str instance")
    return " ".join(text.split())


def _ends_sentence(token: str) -> bool:
    """Report whether token closes a sentence.

    Pre-conditions:
        token is a whitespace free slice of normalized text.
    Post-conditions:
        Returns True only for tokens ending in a terminator whose stem is
        absent from :data:ABBREVIATIONS.
    """
    if not token or token[-1] not in SENTENCE_TERMINATORS:
        return False
    stem = token.rstrip(SENTENCE_TERMINATORS).lower().replace(".", "")
    return stem not in ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Split normalized text into sentences while protecting abbreviations.

    Pre-conditions:
        text contains at least one non-whitespace character.
    Post-conditions:
        Sentences keep their terminator, preserve word order and rejoin to the
        :func:normalize_whitespace output when joined by a single space.
    """
    normalized = normalize_whitespace(text)
    if not normalized:
        raise EmptyTextError("cannot split text without words")
    sentences: list[str] = []
    buffer: list[str] = []
    for token in _WORD_RE.findall(normalized):
        buffer.append(token)
        if _ends_sentence(token):
            sentences.append(" ".join(buffer))
            buffer = []
    if buffer:
        sentences.append(" ".join(buffer))
    return sentences


def estimate_duration_sec(text: str, words_per_minute: float = 150.0) -> float:
    """Estimate the spoken duration of text from a word count.

    Pre-conditions:
        text is a str and words_per_minute is strictly positive.
    Post-conditions:
        The value is rounded to four decimals, is never negative and equals
        zero exactly when text holds no words.
    """
    if not isinstance(text, str):
        raise EmptyTextError("text must be a str instance")
    if words_per_minute <= 0:
        raise ValueError("words_per_minute must be strictly positive")
    words = _WORD_RE.findall(text)
    if not words:
        return 0.0
    return round(len(words) * 60.0 / float(words_per_minute), 4)


def _slice_word(word: str, max_chars: int) -> list[str]:
    """Split an oversized word into slices of at most max_chars.

    Pre-conditions:
        word is a single whitespace free token and max_chars is
        strictly positive.
    Post-conditions:
        The slices concatenate back to word and none exceeds the budget.
    """
    if len(word) <= max_chars:
        return [word]
    return [word[start : start + max_chars] for start in range(0, len(word), max_chars)]


def _hard_split(unit: str, max_chars: int) -> list[str]:
    """Break an oversized unit into word aligned pieces within budget.

    Pre-conditions:
        unit is whitespace normalized and max_chars is strictly
        positive.
    Post-conditions:
        The pieces rejoin to unit when joined by single spaces and every
        piece fits into max_chars characters.
    """
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in unit.split(" "):
        for atom in _slice_word(word, max_chars):
            extra = len(atom) if not current else len(atom) + 1
            if current and current_len + extra > max_chars:
                pieces.append(" ".join(current))
                current = []
                current_len = 0
                extra = len(atom)
            current.append(atom)
            current_len += extra
    if current:
        pieces.append(" ".join(current))
    return pieces


def _make_chunk(index: int, parts: list[str]) -> TextChunk:
    """Build one immutable chunk from already normalized parts.

    Pre-conditions:
        parts is non-empty and every entry is whitespace normalized.
    Post-conditions:
        The chunk joins parts with single spaces and reports the joined
        length together with its estimated spoken duration.
    """
    joined = " ".join(parts)
    return TextChunk(
        index=index,
        text=joined,
        char_count=len(joined),
        estimated_sec=estimate_duration_sec(joined),
    )


def pack_clauses(text: str, config: ChunkConfig) -> list[TextChunk]:
    """Greedily pack sentences into chunks that respect config.

    Pre-conditions:
        text contains at least one non-whitespace character and config
        passed its own validation.
    Post-conditions:
        Chunks arrive in reading order with contiguous index values, each
        chunk stays within config.max_chars characters and the chunk texts
        rejoin to the normalized input. Raises :class:ChunkLimitError when
        the plan would exceed :data:MAX_CHUNKS chunks.
    """
    normalized = normalize_whitespace(text)
    if not normalized:
        raise EmptyTextError("cannot pack text without words")
    if config.preserve_abbreviations:
        units = split_sentences(normalized)
    else:
        units = [unit.strip() for unit in normalized.split(".") if unit.strip()]
    pieces: list[str] = []
    for unit in units:
        if len(unit) <= config.max_chars:
            pieces.append(unit)
        else:
            pieces.extend(_hard_split(unit, config.max_chars))
    if not pieces:
        raise EmptyTextError("text produced no packable units")
    chunks: list[TextChunk] = []
    buffer: list[str] = []
    buffer_len = 0
    for piece in pieces:
        extra = len(piece) if not buffer else len(piece) + 1
        if buffer and buffer_len + extra > config.max_chars:
            chunks.append(_make_chunk(len(chunks), buffer))
            buffer = []
            buffer_len = 0
            extra = len(piece)
        buffer.append(piece)
        buffer_len += extra
    if buffer:
        chunks.append(_make_chunk(len(chunks), buffer))
    if len(chunks) > MAX_CHUNKS:
        raise ChunkLimitError("plan exceeds the configured chunk ceiling")
    if len(chunks) > 1 and chunks[-1].char_count < config.min_chars:
        tail = chunks.pop()
        merged = chunks[-1].text + " " + tail.text
        chunks[-1] = _make_chunk(chunks[-1].index, [merged])
    return chunks


# ---------------------------------------------------------------------------
# Section C (future audio.py): WAV containers and PCM measurements.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WAVHeader:
    """The canonical fields read back from a RIFF WAV container.

    Pre-conditions:
        sample_rate and channels are positive and data_bytes is an
        even frame payload size.
    Post-conditions:
        Instances are immutable and bytes_per_second matches the frame
        layout advertised by the writer.
    """

    sample_rate: int
    channels: int
    bits_per_sample: int
    data_bytes: int

    def bytes_per_second(self) -> int:
        """Return the uncompressed payload throughput of this layout.

        Pre-conditions:
            The header was produced by :func:parse_wav_header.
        Post-conditions:
            The value equals sample_rate * channels * bits_per_sample // 8.
        """
        return self.sample_rate * self.channels * (self.bits_per_sample // 8)


@dataclass(frozen=True)
class PCMStats:
    """Aggregate measurements describing one int16 PCM buffer.

    Pre-conditions:
        sample_count is positive, peak_abs is non-negative and
        rms is the rounded root mean square of the measured samples.
    Post-conditions:
        Instances are immutable summaries that never retain the sample buffer.
    """

    sample_count: int
    peak_abs: int
    rms: float
    duration_sec: float


def _validate_samples(samples: list[int]) -> None:
    """Reject sample sequences that cannot be encoded as int16 PCM.

    Pre-conditions:
        samples is an iterable produced by a caller.
    Post-conditions:
        Either every entry is an int inside the signed 16-bit range or an
        :class:AudioFormatError explains the offending value.
    """
    for sample in samples:
        if isinstance(sample, bool) or not isinstance(sample, int):
            raise AudioFormatError("samples must be int values")
        if sample < INT16_MIN or sample > INT16_MAX:
            raise AudioFormatError("sample outside the signed 16-bit range")


def build_wav_bytes(
    samples: list[int], sample_rate: int = 24000, channels: int = 1
) -> bytes:
    """Serialize int16 PCM samples into a RIFF WAV byte string.

    Pre-conditions:
        samples is non-empty, every entry fits a signed 16-bit integer,
        sample_rate is positive, channels is positive and the sample
        count is a multiple of channels.
    Post-conditions:
        The result starts with the ASCII RIFF magic, has an even length and
        round-trips through :func:parse_wav_header unchanged.
    """
    if not samples:
        raise AudioFormatError("cannot build a WAV without samples")
    if sample_rate <= 0:
        raise AudioFormatError("sample_rate must be strictly positive")
    if channels <= 0:
        raise AudioFormatError("channels must be strictly positive")
    if len(samples) % channels != 0:
        raise AudioFormatError("sample count must be a multiple of channels")
    _validate_samples(samples)
    payload = bytearray()
    for sample in samples:
        payload += struct.pack("<h", sample)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(payload))
    return buffer.getvalue()


def parse_wav_header(raw: bytes) -> WAVHeader:
    """Read the canonical fields back from a RIFF WAV byte string.

    Pre-conditions:
        raw is a complete container written by :func:build_wav_bytes or
        by an equivalent int16 PCM writer.
    Post-conditions:
        The header reports the frame rate, channel count, bits per sample and
        the frame payload size in bytes; malformed input raises
        :class:AudioFormatError.
    """
    if not isinstance(raw, (bytes, bytearray)):
        raise AudioFormatError("raw must be a bytes instance")
    if len(raw) < 44:
        raise AudioFormatError("raw is too short to hold a WAV header")
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise AudioFormatError("payload is not a RIFF/WAVE container")
    try:
        with wave.open(io.BytesIO(bytes(raw)), "rb") as handle:
            frame_bytes = handle.getnframes() * handle.getsampwidth() * handle.getnchannels()
            return WAVHeader(
                sample_rate=handle.getframerate(),
                channels=handle.getnchannels(),
                bits_per_sample=handle.getsampwidth() * 8,
                data_bytes=frame_bytes,
            )
    except wave.Error as exc:
        raise AudioFormatError("unreadable WAV header") from exc


def compute_pcm_stats(samples: list[int], sample_rate: int = 24000) -> PCMStats:
    """Summarize int16 PCM samples with peak, RMS and duration figures.

    Pre-conditions:
        samples is non-empty, every entry fits a signed 16-bit integer and
        sample_rate is strictly positive.
    Post-conditions:
        peak_abs is the largest absolute sample value, rms is the root
        mean square rounded to six decimals and duration_sec equals the
        sample count divided by sample_rate rounded to six decimals.
    """
    if sample_rate <= 0:
        raise AudioFormatError("sample_rate must be strictly positive")
    if not samples:
        raise AudioFormatError("cannot summarize an empty sample list")
    _validate_samples(samples)
    total = 0
    peak = 0
    for sample in samples:
        total += sample * sample
        magnitude = abs(sample)
        if magnitude > peak:
            peak = magnitude
    rms = math.sqrt(total / len(samples))
    return PCMStats(
        sample_count=len(samples),
        peak_abs=peak,
        rms=round(rms, 6),
        duration_sec=round(len(samples) / float(sample_rate), 6),
    )


def concatenate_pcm_with_silence(
    segments: list[list[int]], silence_ms: int, sample_rate: int = 24000
) -> list[int]:
    """Join segments inserting silence_ms of zeros between neighbours.

    Pre-conditions:
        segments is non-empty, holds only int16 valued lists,
        silence_ms lies within 0 and :data:SILENCE_SAMPLES_CAP_MS and
        sample_rate is strictly positive.
    Post-conditions:
        The returned list preserves segment order, inserts exactly
        round(sample_rate * silence_ms / 1000) zeros between neighbours and
        never mutates the caller lists.
    """
    if sample_rate <= 0:
        raise AudioFormatError("sample_rate must be strictly positive")
    if silence_ms < 0:
        raise AudioFormatError("silence_ms must be non-negative")
    if silence_ms > SILENCE_SAMPLES_CAP_MS:
        raise AudioFormatError("silence_ms exceeds the configured ceiling")
    if not segments:
        raise AudioFormatError("at least one segment is required")
    for segment in segments:
        _validate_samples(segment)
    silence_len = int(round(sample_rate * silence_ms / 1000.0))
    silence = [0] * silence_len
    merged: list[int] = []
    for position, segment in enumerate(segments):
        if position and silence_len:
            merged.extend(silence)
        merged.extend(segment)
    if not merged:
        raise AudioFormatError("segments contain no samples")
    return merged


def synthesize_plan_summary(text: str, config: ChunkConfig) -> dict[str, int | float]:
    """Report planning metrics for one text-to-speech request.

    Pre-conditions:
        text contains at least one non-whitespace character and config
        passed its own validation.
    Post-conditions:
        The mapping always holds chunk_count, total_chars and
        max_chunk_chars as int values plus estimated_sec as a
        float rounded to four decimals.
    """
    chunks = pack_clauses(text, config)
    total_chars = sum(chunk.char_count for chunk in chunks)
    estimated = sum(chunk.estimated_sec for chunk in chunks)
    return {
        "chunk_count": len(chunks),
        "total_chars": total_chars,
        "estimated_sec": round(estimated, 4),
        "max_chunk_chars": max(chunk.char_count for chunk in chunks),
    }
`

	m["tests/test_m17.py"] = `"""Baseline tests for the M17 text-to-speech monolith.

Pre-conditions:
    benchpy.m17.tts_monolith is importable and still unrefactored.
Post-conditions:
    Every assertion below passes, pinning the behaviour that a Tier-2 split
    into errors.py, chunking.py and audio.py must preserve.
"""

import unittest

from benchpy.m17 import tts_monolith
from benchpy.m17.tts_monolith import (
    AudioFormatError,
    ChunkConfig,
    ChunkLimitError,
    EmptyTextError,
    TTSError,
    build_wav_bytes,
    compute_pcm_stats,
    concatenate_pcm_with_silence,
    estimate_duration_sec,
    normalize_whitespace,
    pack_clauses,
    parse_wav_header,
    split_sentences,
    synthesize_plan_summary,
)


class TestErrors(unittest.TestCase):
    def test_errors_share_a_common_base(self) -> None:
        for error in (EmptyTextError, ChunkLimitError, AudioFormatError):
            self.assertTrue(issubclass(error, TTSError))

    def test_empty_text_is_rejected(self) -> None:
        with self.assertRaises(EmptyTextError):
            split_sentences("   \n\t ")


class TestChunking(unittest.TestCase):
    def test_normalize_whitespace(self) -> None:
        self.assertEqual(normalize_whitespace("  a\n\tb   c "), "a b c")

    def test_split_sentences_protects_abbreviations(self) -> None:
        self.assertEqual(
            split_sentences("Hello world. Goodbye."), ["Hello world.", "Goodbye."]
        )
        self.assertEqual(
            split_sentences("Mr. Smith went home."), ["Mr. Smith went home."]
        )

    def test_pack_clauses_respects_budget(self) -> None:
        chunks = pack_clauses("One two three. Four five.", ChunkConfig(max_chars=20))
        self.assertEqual([chunk.index for chunk in chunks], list(range(len(chunks))))
        self.assertTrue(all(chunk.char_count <= 20 for chunk in chunks))
        self.assertTrue(all(chunk.estimated_sec > 0.0 for chunk in chunks))
        self.assertEqual(
            " ".join(chunk.text for chunk in chunks), "One two three. Four five."
        )

    def test_pack_clauses_rejects_inconsistent_config(self) -> None:
        with self.assertRaises(ChunkLimitError):
            ChunkConfig(max_chars=4, min_chars=8)

    def test_estimate_duration_sec(self) -> None:
        self.assertAlmostEqual(estimate_duration_sec("one two three", 120.0), 1.5)
        self.assertEqual(estimate_duration_sec("   "), 0.0)


class TestAudio(unittest.TestCase):
    def test_wav_round_trip(self) -> None:
        samples = [0, 1000, -1000, 32767, -32768]
        raw = build_wav_bytes(samples, sample_rate=8000, channels=1)
        self.assertEqual(raw[:4], b"RIFF")
        header = parse_wav_header(raw)
        self.assertEqual(header.sample_rate, 8000)
        self.assertEqual(header.channels, 1)
        self.assertEqual(header.bits_per_sample, 16)
        self.assertEqual(header.data_bytes, 2 * len(samples))

    def test_build_wav_bytes_rejects_out_of_range(self) -> None:
        with self.assertRaises(AudioFormatError):
            build_wav_bytes([70000])

    def test_compute_pcm_stats(self) -> None:
        stats = compute_pcm_stats([0, 2, -2, 0], sample_rate=8)
        self.assertEqual(stats.sample_count, 4)
        self.assertEqual(stats.peak_abs, 2)
        self.assertAlmostEqual(stats.rms, 1.4142135, places=5)
        self.assertAlmostEqual(stats.duration_sec, 0.5)

    def test_concatenate_pcm_with_silence(self) -> None:
        merged = concatenate_pcm_with_silence([[1, 2], [3]], 250, sample_rate=8)
        self.assertEqual(merged, [1, 2, 0, 0, 3])

    def test_synthesize_plan_summary(self) -> None:
        summary = synthesize_plan_summary(
            "Alpha beta gamma. Delta epsilon.", ChunkConfig(max_chars=40)
        )
        self.assertEqual(
            set(summary),
            {"chunk_count", "total_chars", "estimated_sec", "max_chunk_chars"},
        )
        self.assertGreaterEqual(summary["chunk_count"], 1)
        self.assertEqual(summary["total_chars"], 32)
        self.assertIsInstance(summary["estimated_sec"], float)


class TestPublicSurface(unittest.TestCase):
    def test_all_exports_are_importable(self) -> None:
        required = (
            "TTSError",
            "ChunkConfig",
            "TextChunk",
            "WAVHeader",
            "PCMStats",
            "pack_clauses",
            "build_wav_bytes",
            "synthesize_plan_summary",
        )
        for name in required:
            self.assertIn(name, tts_monolith.__all__)
        for name in tts_monolith.__all__:
            self.assertTrue(hasattr(tts_monolith, name), name)


if __name__ == "__main__":
    unittest.main()
`
}

// addPyTier2M18 contributes the Tier-2 Python fixtures for milestone M18.
//
// Pre-conditions: m is a non-nil mutable map owned by the calling fixture set.
// Post-conditions: M18 fixtures are inserted under repository-relative paths;
// m is left untouched while this hook remains a stub.
func addPyTier2M18(m map[string]string) {
	m["src/benchpy/m18/__init__.py"] = `"""BenchPy milestone M18: vertical video composition pipeline.

The package surface is intentionally a thin re-export layer over
benchpy.m18.video_monolith so that a future Tier-2 refactor may split the
monolith into errors.py, models.py and media.py without touching callers.

Pre-conditions:
    - The project is installed with the src layout so that benchpy.m18 is
      importable and benchpy.m18.video_monolith exists.

Post-conditions:
    - Every public symbol of the monolith is reachable as an attribute of
      this package, so callers may write "from benchpy.m18 import ClipSegment".
    - __all__ lists exactly the re-exported names and nothing else.
"""

from benchpy.m18.video_monolith import (
    ClipSegment,
    FrameSpec,
    InvalidDimensionError,
    InvalidTimelineError,
    RenderPlan,
    SafeZone,
    SubtitleLayoutError,
    VideoError,
    align_dimensions,
    build_ffmpeg_scale_filter,
    build_render_plan,
    compute_frame_count,
    format_ass_timestamp,
    validate_frame_spec,
    validate_segments,
    validate_vertical_safe_zone,
)

__all__ = [
    "ClipSegment",
    "FrameSpec",
    "InvalidDimensionError",
    "InvalidTimelineError",
    "RenderPlan",
    "SafeZone",
    "SubtitleLayoutError",
    "VideoError",
    "align_dimensions",
    "build_ffmpeg_scale_filter",
    "build_render_plan",
    "compute_frame_count",
    "format_ass_timestamp",
    "validate_frame_spec",
    "validate_segments",
    "validate_vertical_safe_zone",
]
`
	m["src/benchpy/m18/video_monolith.py"] = `"""Vertical video composition pipeline for BenchPy milestone M18.

The module ships as one monolith and is organised into three logical
sections so a future Tier-2 refactor can move Section A into errors.py,
Section B into models.py and Section C into media.py while keeping the
__all__ re-exports below inside this file.

    Section A: error hierarchy.
    Section B: immutable timeline and canvas models plus their validators.
    Section C: geometry, timing and filter-string helpers.

Pre-conditions:
    - Python 3.14 with the standard library only (math, dataclasses).
    - Callers pass pixel sizes as ints and every timing value as seconds in
      finite floats.

Post-conditions:
    - Each public call returns a value obeying the documented invariants or
      raises a VideoError subclass; no partially validated object escapes.
    - Importing this module has no side effects: it opens no files, binds no
      sockets and spawns no subprocesses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "ClipSegment",
    "FrameSpec",
    "InvalidDimensionError",
    "InvalidTimelineError",
    "RenderPlan",
    "SafeZone",
    "SubtitleLayoutError",
    "VideoError",
    "align_dimensions",
    "build_ffmpeg_scale_filter",
    "build_render_plan",
    "compute_frame_count",
    "format_ass_timestamp",
    "validate_frame_spec",
    "validate_segments",
    "validate_vertical_safe_zone",
]

DEFAULT_ALIGNMENT_MULTIPLE: int = 32
MAX_DIMENSION: int = 8192
MAX_FPS: float = 240.0
MIN_SAFE_USABLE_PX: int = 64
MAX_TIMELINE_SEC: float = 36000.0


# ---------------------------------------------------------------------------
# Section A - error hierarchy (future errors.py)
# ---------------------------------------------------------------------------


class VideoError(Exception):
    """Base class for every failure raised by the M18 video pipeline.

    Pre-conditions:
        - None; this class is never raised directly, only through subclasses.

    Post-conditions:
        - Callers that do not care about the failure category can catch
          VideoError and still read a human readable message.
    """


class InvalidDimensionError(VideoError):
    """Raised when pixel geometry violates the encoder contract.

    Pre-conditions:
        - The raising site has measured a width, a height or an alignment
          multiple.

    Post-conditions:
        - The message names the offending numeric value so a CLI can echo it
          back to the operator unchanged.
    """


class InvalidTimelineError(VideoError):
    """Raised when segment timing cannot be rendered.

    Pre-conditions:
        - The raising site holds frame-rate or segment timing information.

    Post-conditions:
        - The message identifies the clip identifier or timing value at fault,
          which keeps the failure reproducible in a bug report.
    """


class SubtitleLayoutError(VideoError):
    """Raised when subtitle geometry cannot fit the vertical safe zone.

    Pre-conditions:
        - The raising site has compared safe-zone margins against the canvas
          size.

    Post-conditions:
        - Callers may downgrade the failure to a warning because rendering can
          continue with the subtitle track disabled.
    """


# ---------------------------------------------------------------------------
# Section B - timeline and canvas models (future models.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrameSpec:
    """Canvas geometry: pixel width, pixel height and frames per second.

    Pre-conditions:
        - width and height are whole pixels taken from a known target profile,
          for example 1080 x 1920 for a vertical short.
        - fps is a positive float such as 24.0, 29.97 or 60.0.

    Post-conditions:
        - Instances are immutable, so a render plan can safely share its spec
          with caches and worker threads.
    """

    width: int
    height: int
    fps: float


@dataclass(frozen=True, slots=True)
class ClipSegment:
    """A half-open slice of source media placed on the output timeline.

    Pre-conditions:
        - clip_id is a stable, non-empty identifier for the source asset.
        - start_sec and end_sec are seconds on the output timeline.

    Post-conditions:
        - Instances hold no derived state; validate_segments decides whether
          the slice is renderable and build_render_plan orders the slices.
    """

    clip_id: str
    start_sec: float
    end_sec: float
    transition: str = "cut"


@dataclass(frozen=True, slots=True)
class SafeZone:
    """Margins keeping burned-in text clear of platform UI chrome.

    Pre-conditions:
        - margin_l, margin_r and margin_v are pixel counts for the left edge,
          the right edge and each of the top/bottom bands respectively.

    Post-conditions:
        - The triple is immutable, so a layout preset can be shared between
          several render plans.
    """

    margin_l: int
    margin_r: int
    margin_v: int


@dataclass(frozen=True, slots=True)
class RenderPlan:
    """Fully validated description of a single render job.

    Pre-conditions:
        - frame passed validate_frame_spec and segments passed
          validate_segments before the plan is constructed.

    Post-conditions:
        - total_duration_sec and total_frames agree with segments, so a worker
          may trust the plan without re-deriving the numbers.
    """

    frame: FrameSpec
    segments: list[ClipSegment]
    total_duration_sec: float
    total_frames: int


def validate_frame_spec(spec: FrameSpec) -> None:
    """Check a canvas spec against the encoder contract.

    Pre-conditions:
        - spec is a FrameSpec built from caller supplied geometry.

    Post-conditions:
        - Returns None when width and height are positive, even and at most
          MAX_DIMENSION pixels and when fps lies in (0.0, MAX_FPS].
        - Raises InvalidDimensionError for unusable pixel geometry and
          InvalidTimelineError for an unusable frame rate.
    """
    if spec.width <= 0 or spec.height <= 0:
        raise InvalidDimensionError(
            "width and height must be positive pixels: got "
            + str(spec.width)
            + "x"
            + str(spec.height)
        )
    if spec.width % 2 != 0 or spec.height % 2 != 0:
        raise InvalidDimensionError(
            "width and height must be even for yuv420p: got "
            + str(spec.width)
            + "x"
            + str(spec.height)
        )
    if spec.width > MAX_DIMENSION or spec.height > MAX_DIMENSION:
        raise InvalidDimensionError(
            "dimension exceeds the " + str(MAX_DIMENSION) + " pixel ceiling"
        )
    if not math.isfinite(spec.fps) or spec.fps <= 0.0 or spec.fps > MAX_FPS:
        raise InvalidTimelineError("fps must lie in (0, " + str(MAX_FPS) + "]: got " + str(spec.fps))


def validate_segments(segments: list[ClipSegment]) -> float:
    """Validate a timeline and return its summed duration in seconds.

    Pre-conditions:
        - segments is a list of ClipSegment values; ordering is irrelevant.

    Post-conditions:
        - Returns the sum of (end_sec - start_sec) over all segments.
        - Raises InvalidTimelineError when the list is empty, when a clip_id or
          transition is blank, when start_sec is negative, when end_sec does
          not exceed start_sec, when the timeline exceeds MAX_TIMELINE_SEC or
          when two segments overlap.
    """
    if not segments:
        raise InvalidTimelineError("timeline is empty: at least one clip segment is required")
    ordered: list[ClipSegment] = sorted(segments, key=lambda seg: (seg.start_sec, seg.end_sec))
    previous: ClipSegment | None = None
    total: float = 0.0
    for seg in ordered:
        if not seg.clip_id or not seg.clip_id.strip():
            raise InvalidTimelineError("clip_id must be a non-empty identifier")
        if not seg.transition or not seg.transition.strip():
            raise InvalidTimelineError("transition must be named for clip " + seg.clip_id)
        if seg.start_sec < 0.0:
            raise InvalidTimelineError("negative start time for clip " + seg.clip_id)
        if seg.end_sec <= seg.start_sec:
            raise InvalidTimelineError("end_sec must exceed start_sec for clip " + seg.clip_id)
        if seg.end_sec > MAX_TIMELINE_SEC:
            raise InvalidTimelineError("timeline exceeds " + str(MAX_TIMELINE_SEC) + " seconds")
        if previous is not None and seg.start_sec < previous.end_sec:
            raise InvalidTimelineError(
                "clip " + seg.clip_id + " overlaps clip " + previous.clip_id
            )
        previous = seg
        total += seg.end_sec - seg.start_sec
    return total


# ---------------------------------------------------------------------------
# Section C - geometry, timing and filter helpers (future media.py)
# ---------------------------------------------------------------------------


def _round_to_nearest_multiple(value: int, multiple: int) -> int:
    """Round value to the closest multiple, never below one multiple.

    Pre-conditions:
        - value is positive and multiple is positive.

    Post-conditions:
        - The result is a positive multiple of multiple and differs from value
          by at most half a multiple.
    """
    rounded: int = ((value + multiple // 2) // multiple) * multiple
    if rounded < multiple:
        rounded = multiple
    return rounded


def align_dimensions(width: int, height: int, multiple: int = DEFAULT_ALIGNMENT_MULTIPLE) -> tuple[int, int]:
    """Snap a canvas size to the encoder's preferred alignment multiple.

    Pre-conditions:
        - width and height are positive pixel counts and multiple is positive.

    Post-conditions:
        - Returns a (width, height) pair of positive multiples of multiple,
          each the nearest such multiple to the requested value.
        - Raises InvalidDimensionError for non-positive inputs.
    """
    if multiple <= 0:
        raise InvalidDimensionError("alignment multiple must be positive: got " + str(multiple))
    if width <= 0 or height <= 0:
        raise InvalidDimensionError(
            "width and height must be positive pixels: got " + str(width) + "x" + str(height)
        )
    return _round_to_nearest_multiple(width, multiple), _round_to_nearest_multiple(height, multiple)


def validate_vertical_safe_zone(zone: SafeZone, width: int = 1080, height: int = 1920) -> bool:
    """Decide whether enough canvas survives the safe-zone margins.

    Pre-conditions:
        - width and height describe the aligned canvas actually being rendered.

    Post-conditions:
        - Returns True when the horizontal band remaining between the side
          margins and the band remaining after the top and bottom margins both
          measure at least MIN_SAFE_USABLE_PX pixels.
        - Returns False when either band is too narrow for subtitle text.
        - Raises SubtitleLayoutError for a non-positive canvas or a negative
          margin.
    """
    if width <= 0 or height <= 0:
        raise SubtitleLayoutError("canvas size must be positive: got " + str(width) + "x" + str(height))
    if zone.margin_l < 0 or zone.margin_r < 0 or zone.margin_v < 0:
        raise SubtitleLayoutError("safe zone margins must be non-negative")
    usable_width: int = width - zone.margin_l - zone.margin_r
    usable_height: int = height - 2 * zone.margin_v
    return usable_width >= MIN_SAFE_USABLE_PX and usable_height >= MIN_SAFE_USABLE_PX


def compute_frame_count(duration_sec: float, fps: float) -> int:
    """Convert a duration into an inclusive frame count for a fixed rate.

    Pre-conditions:
        - duration_sec is a finite, non-negative number of seconds.
        - fps is a finite, positive number.

    Post-conditions:
        - Returns the nearest integer to duration_sec * fps, so a zero
          duration yields zero frames and never a negative count.
        - Raises InvalidTimelineError when either input is unusable.
    """
    if not math.isfinite(duration_sec) or duration_sec < 0.0:
        raise InvalidTimelineError("duration_sec must be finite and non-negative: got " + str(duration_sec))
    if not math.isfinite(fps) or fps <= 0.0:
        raise InvalidTimelineError("fps must be finite and positive: got " + str(fps))
    return int(math.floor(duration_sec * fps + 0.5))


def format_ass_timestamp(seconds: float) -> str:
    """Render a time in seconds as an ASS style H:MM:SS.cc stamp.

    Pre-conditions:
        - seconds is a finite value in [0.0, MAX_TIMELINE_SEC].

    Post-conditions:
        - Returns a stamp of the form "H:MM:SS.cc" with zero padded minutes,
          seconds and centiseconds, rounded to the nearest centisecond.
        - Raises InvalidTimelineError for negative, non-finite or over-long
          values, because the ASS hour field holds a single digit.
    """
    if not math.isfinite(seconds) or seconds < 0.0:
        raise InvalidTimelineError("seconds must be finite and non-negative: got " + str(seconds))
    if seconds > MAX_TIMELINE_SEC:
        raise InvalidTimelineError("seconds exceeds the single digit hour field: " + str(seconds))
    total_centiseconds: int = int(math.floor(seconds * 100.0 + 0.5))
    hours, remainder = divmod(total_centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def build_render_plan(width: int, height: int, fps: float, segments: list[ClipSegment]) -> RenderPlan:
    """Align a canvas, validate the timeline and return a render plan.

    Pre-conditions:
        - width, height and fps describe the requested output profile.
        - segments is non-empty and renderable; ordering is irrelevant.

    Post-conditions:
        - Returns a RenderPlan whose frame dimensions are aligned to
          DEFAULT_ALIGNMENT_MULTIPLE and whose total_frames equals
          compute_frame_count(total_duration_sec, fps).
        - Segments are stored sorted by start time.
        - Raises InvalidDimensionError or InvalidTimelineError when the inputs
          are unusable, as reported by the validators.
    """
    aligned_width, aligned_height = align_dimensions(width, height)
    spec: FrameSpec = FrameSpec(width=aligned_width, height=aligned_height, fps=fps)
    validate_frame_spec(spec)
    total_duration: float = validate_segments(segments)
    ordered: list[ClipSegment] = sorted(segments, key=lambda seg: (seg.start_sec, seg.end_sec))
    return RenderPlan(
        frame=spec,
        segments=ordered,
        total_duration_sec=total_duration,
        total_frames=compute_frame_count(total_duration, fps),
    )


def build_ffmpeg_scale_filter(spec: FrameSpec) -> str:
    """Build the scale filter string for a validated canvas spec.

    Pre-conditions:
        - spec is expected to have passed validate_frame_spec already; the
          contract is re-checked defensively here.

    Post-conditions:
        - Returns "scale=W:H:flags=lanczos" with the spec dimensions embedded,
          ready for concatenation into an ffmpeg filter chain.
        - Raises InvalidDimensionError or InvalidTimelineError when the spec is
          unusable.
    """
    validate_frame_spec(spec)
    return f"scale={spec.width}:{spec.height}:flags=lanczos"
`
	m["tests/test_m18.py"] = `"""Unit tests for the M18 vertical video composition pipeline.

Pre-conditions:
    - The src layout is importable so that benchpy.m18 resolves.

Post-conditions:
    - Each assertion documents one pipeline invariant and the suite passes
      offline, without ffmpeg, files or network access.
"""

import unittest

from benchpy.m18.video_monolith import (
    ClipSegment,
    FrameSpec,
    InvalidDimensionError,
    InvalidTimelineError,
    RenderPlan,
    SafeZone,
    SubtitleLayoutError,
    VideoError,
    align_dimensions,
    build_ffmpeg_scale_filter,
    build_render_plan,
    compute_frame_count,
    format_ass_timestamp,
    validate_frame_spec,
    validate_segments,
    validate_vertical_safe_zone,
)
from benchpy.m18.video_monolith import __all__ as MONOLITH_ALL


def _timeline() -> list[ClipSegment]:
    return [
        ClipSegment("intro", 0.0, 2.5),
        ClipSegment("body", 2.5, 5.0, "fade"),
    ]


class M18PipelineTests(unittest.TestCase):
    def test_error_hierarchy(self) -> None:
        for error_class in (InvalidDimensionError, InvalidTimelineError, SubtitleLayoutError):
            self.assertTrue(issubclass(error_class, VideoError))
        with self.assertRaises(VideoError):
            raise InvalidTimelineError("boom")

    def test_align_dimensions(self) -> None:
        self.assertEqual(align_dimensions(1080, 1920), (1088, 1920))
        self.assertEqual(align_dimensions(100, 108, 16), (96, 112))
        with self.assertRaises(InvalidDimensionError):
            align_dimensions(0, 1920)
        with self.assertRaises(InvalidDimensionError):
            align_dimensions(1080, 1920, 0)

    def test_validate_frame_spec(self) -> None:
        self.assertIsNone(validate_frame_spec(FrameSpec(1088, 1920, 29.97)))
        with self.assertRaises(InvalidDimensionError):
            validate_frame_spec(FrameSpec(1081, 1920, 30.0))
        with self.assertRaises(InvalidTimelineError):
            validate_frame_spec(FrameSpec(1088, 1920, 0.0))

    def test_validate_segments(self) -> None:
        self.assertEqual(validate_segments(_timeline()), 5.0)
        with self.assertRaises(InvalidTimelineError):
            validate_segments([ClipSegment("a", 0.0, 3.0), ClipSegment("b", 2.0, 4.0)])
        with self.assertRaises(InvalidTimelineError):
            validate_segments([ClipSegment("a", -1.0, 2.0)])
        with self.assertRaises(InvalidTimelineError):
            validate_segments([])

    def test_validate_vertical_safe_zone(self) -> None:
        self.assertTrue(validate_vertical_safe_zone(SafeZone(100, 100, 120)))
        self.assertFalse(validate_vertical_safe_zone(SafeZone(600, 600, 1600), 1080, 1920))
        with self.assertRaises(SubtitleLayoutError):
            validate_vertical_safe_zone(SafeZone(-1, 0, 0))

    def test_timestamps_and_frame_counts(self) -> None:
        self.assertEqual(format_ass_timestamp(0.0), "0:00:00.00")
        self.assertEqual(format_ass_timestamp(3661.5), "1:01:01.50")
        with self.assertRaises(InvalidTimelineError):
            format_ass_timestamp(-0.5)
        self.assertEqual(compute_frame_count(10.0, 29.97), 300)
        with self.assertRaises(InvalidTimelineError):
            compute_frame_count(1.0, 0.0)

    def test_build_render_plan(self) -> None:
        plan = build_render_plan(1080, 1920, 30.0, _timeline())
        self.assertIsInstance(plan, RenderPlan)
        self.assertEqual((plan.frame.width, plan.frame.height), (1088, 1920))
        self.assertAlmostEqual(plan.total_duration_sec, 5.0)
        self.assertEqual(plan.total_frames, 150)
        self.assertEqual([seg.clip_id for seg in plan.segments], ["intro", "body"])
        with self.assertRaises(InvalidTimelineError):
            build_render_plan(1080, 1920, -1.0, _timeline())

    def test_build_ffmpeg_scale_filter(self) -> None:
        self.assertEqual(build_ffmpeg_scale_filter(FrameSpec(1088, 1920, 30.0)),
                         "scale=1088:1920:flags=lanczos")
        with self.assertRaises(InvalidDimensionError):
            build_ffmpeg_scale_filter(FrameSpec(721, 1280, 30.0))

    def test_public_surface(self) -> None:
        self.assertEqual(MONOLITH_ALL, sorted(MONOLITH_ALL))
        import benchpy.m18 as m18

        for name in MONOLITH_ALL:
            self.assertTrue(hasattr(m18, name))
            self.assertIn(name, m18.__all__)


if __name__ == "__main__":
    unittest.main()
`
}

// addPyTier2M19 contributes the Tier-2 Python fixtures for milestone M19.
//
// Pre-conditions: m is a non-nil mutable map owned by the calling fixture set.
// Post-conditions: the M19 package re-export, the three-section alignment/WER
// monolith and its unittest baseline are inserted under repository-relative
// paths so a later Tier-2 refactor can split the monolith without touching
// the import paths used by tests.
func addPyTier2M19(m map[string]string) {
	m["src/benchpy/m19/__init__.py"] = `"""Package surface for the M19 forced-alignment and WER helpers.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy, and the aligner_monolith module imports with the
    Python 3.14 standard library alone.
Post-conditions:
    Importing this package re-exports every symbol named in __all__, so
    "from benchpy.m19 import compute_wer" works and a star import binds
    exactly the fourteen public names exposed by the monolith.
"""

from __future__ import annotations

from benchpy.m19.aligner_monolith import (
    AlignedSegment,
    AlignerError,
    AlignmentMismatchError,
    EmptyTranscriptError,
    TimedWord,
    TimingBoundsError,
    WERResult,
    align_and_score,
    compute_wer,
    distribute_word_timings,
    levenshtein_counts,
    merge_adjacent_segments,
    normalize_tokens,
    validate_monotonic_words,
)

__all__ = [
    "AlignedSegment",
    "AlignerError",
    "AlignmentMismatchError",
    "EmptyTranscriptError",
    "TimedWord",
    "TimingBoundsError",
    "WERResult",
    "align_and_score",
    "compute_wer",
    "distribute_word_timings",
    "levenshtein_counts",
    "merge_adjacent_segments",
    "normalize_tokens",
    "validate_monotonic_words",
]
`

	m["src/benchpy/m19/aligner_monolith.py"] = `"""Forced-alignment and word-error-rate monolith for milestone M19.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy. Transcripts arrive as plain str values and every
    timing window is expressed in finite float seconds.
Post-conditions:
    The module binds every error, dataclass and helper listed in __all__ and is
    organised into three labelled sections so a future Tier-2 refactor can split
    this file into errors.py, wer.py and segments.py while aligner_monolith.py
    keeps re-exporting the identical public symbols.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

__all__ = [
    "AlignedSegment",
    "AlignerError",
    "AlignmentMismatchError",
    "EmptyTranscriptError",
    "TimedWord",
    "TimingBoundsError",
    "WERResult",
    "align_and_score",
    "compute_wer",
    "distribute_word_timings",
    "levenshtein_counts",
    "merge_adjacent_segments",
    "normalize_tokens",
    "validate_monotonic_words",
]

_TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
_MIN_CONFIDENCE = 0.0
_MAX_CONFIDENCE = 1.0


# ---------------------------------------------------------------------------
# Section A - future errors.py: the AlignerError exception hierarchy.
# ---------------------------------------------------------------------------
class AlignerError(Exception):
    """Base class for every failure raised by the M19 alignment pipeline.

    Pre-conditions:
        Constructed with a non-empty human readable message describing the
        offending transcript, timing window or segment identifier.
    Post-conditions:
        The instance behaves like a regular Exception, so an "except
        AlignerError" clause catches every M19 specific failure and str(exc)
        reproduces the message handed to the constructor.
    """

    def __init__(self, message: str) -> None:
        """Attach message to the exception instance.

        Pre-conditions:
            message is a str produced by the failing helper.
        Post-conditions:
            self.message equals message and Exception.args is (message,).
        """
        super().__init__(message)
        self.message = message


class EmptyTranscriptError(AlignerError):
    """Raised when a transcript normalises to zero usable word tokens.

    Pre-conditions:
        Raised only after normalisation, never for a merely short transcript,
        and the offending text is described inside the message.
    Post-conditions:
        isinstance(exc, AlignerError) holds and callers may retry with a
        non-empty transcript because no partial alignment was produced.
    """


class TimingBoundsError(AlignerError):
    """Raised when a timing window is negative, inverted or non-finite.

    Pre-conditions:
        Detected before any word timing arithmetic runs, so the caller learns
        about the bad window rather than about a transcription problem.
    Post-conditions:
        isinstance(exc, AlignerError) holds, the rejected window is named in
        the message and all inputs are left unmutated.
    """


class AlignmentMismatchError(AlignerError):
    """Raised when words, timings and transcripts disagree with each other.

    Pre-conditions:
        Reserved for structural inconsistencies such as a blank segment
        identifier or a word list that lost tokens during alignment.
    Post-conditions:
        isinstance(exc, AlignerError) holds and no partially aligned segment
        is returned to the caller.
    """


# ---------------------------------------------------------------------------
# Section B - future wer.py: token normalisation and word error rate scoring.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WERResult:
    """Word error rate breakdown for one reference/hypothesis pair.

    Pre-conditions:
        substitutions, deletions and insertions are non-negative counts and
        reference_words is strictly positive.
    Post-conditions:
        The instance is immutable and wer equals
        (substitutions + deletions + insertions) / reference_words.
    """

    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    wer: float

    def total_errors(self) -> int:
        """Return the number of word level errors recorded here.

        Pre-conditions:
            The class invariants above still hold for this instance.
        Post-conditions:
            substitutions + deletions + insertions is returned and the
            instance is not mutated.
        """
        return self.substitutions + self.deletions + self.insertions


def normalize_tokens(text: str) -> list[str]:
    """Lower-case text and split it into alphanumeric word tokens.

    Pre-conditions:
        text is a str; punctuation, slashes and unicode whitespace are
        tolerated and dropped rather than rejected.
    Post-conditions:
        A new list of lower-case tokens is returned, the input string stays
        untouched and contractions keep their inner apostrophe so "don't"
        remains a single token.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return _TOKEN_PATTERN.findall(text.lower())


def levenshtein_counts(
    ref_tokens: list[str],
    hyp_tokens: list[str],
) -> tuple[int, int, int]:
    """Compute the aligned substitution/deletion/insertion triple.

    Pre-conditions:
        Both arguments are sequences of already normalised tokens ordered as
        spoken and neither contains a None entry.
    Post-conditions:
        (substitutions, deletions, insertions) is returned with three
        non-negative ints satisfying substitutions + deletions ==
        len(ref_tokens) and substitutions + insertions == len(hyp_tokens); an
        empty reference yields (0, 0, len(hyp_tokens)).
    """
    rows = len(ref_tokens) + 1
    cols = len(hyp_tokens) + 1
    costs: list[list[int]] = [[0] * cols for _ in range(rows)]
    ops: list[list[str]] = [[""] * cols for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = row
        ops[row][0] = "delete"
    for col in range(1, cols):
        costs[0][col] = col
        ops[0][col] = "insert"
    for row in range(1, rows):
        for col in range(1, cols):
            same_token = ref_tokens[row - 1] == hyp_tokens[col - 1]
            candidates = [
                (costs[row - 1][col - 1] + (0 if same_token else 1), "match" if same_token else "substitute"),
                (costs[row - 1][col] + 1, "delete"),
                (costs[row][col - 1] + 1, "insert"),
            ]
            costs[row][col], ops[row][col] = min(candidates)
    substitutions = 0
    deletions = 0
    insertions = 0
    row = len(ref_tokens)
    col = len(hyp_tokens)
    while row > 0 or col > 0:
        operation = ops[row][col]
        if operation == "match":
            row -= 1
            col -= 1
        elif operation == "substitute":
            substitutions += 1
            row -= 1
            col -= 1
        elif operation == "delete":
            deletions += 1
            row -= 1
        elif operation == "insert":
            insertions += 1
            col -= 1
        else:
            row -= 1
            col -= 1
    return substitutions, deletions, insertions


def compute_wer(reference: str, hypothesis: str) -> WERResult:
    """Score hypothesis against reference with a classical WER edit path.

    Pre-conditions:
        Both arguments are str transcripts, the reference must contain at least
        one token after normalisation and both texts stay small enough for an
        O(len(ref) * len(hyp)) edit graph.
    Post-conditions:
        A frozen WERResult is returned whose reference_words equals the number
        of reference tokens and whose wer is 0.0 only for an exact token match;
        an empty reference raises EmptyTranscriptError.
    """
    ref_tokens = normalize_tokens(reference)
    hyp_tokens = normalize_tokens(hypothesis)
    if not ref_tokens:
        raise EmptyTranscriptError("reference transcript contains no word tokens")
    substitutions, deletions, insertions = levenshtein_counts(ref_tokens, hyp_tokens)
    reference_words = len(ref_tokens)
    errors = substitutions + deletions + insertions
    return WERResult(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_words=reference_words,
        wer=errors / reference_words,
    )


# ---------------------------------------------------------------------------
# Section C - future segments.py: timed words and aligned segments.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TimedWord:
    """A single word plus its half-open timing window in seconds.

    Pre-conditions:
        word is a non-blank token, 0.0 <= start_sec <= end_sec and
        _MIN_CONFIDENCE <= confidence <= _MAX_CONFIDENCE.
    Post-conditions:
        Instances are immutable value objects that sort cleanly by start_sec
        and confidence defaults to 1.0 when the caller has no score to report.
    """

    word: str
    start_sec: float
    end_sec: float
    confidence: float = 1.0


@dataclass
class AlignedSegment:
    """A contiguous run of forced-aligned words sharing one timeline window.

    Pre-conditions:
        segment_id is non-empty, end_sec >= start_sec and words is a monotonic
        list produced by distribute_word_timings or merge_adjacent_segments.
    Post-conditions:
        The dataclass exposes segment_id, start_sec, end_sec and words, and
        words may be empty only for a synthetic placeholder segment.
    """

    segment_id: str
    start_sec: float
    end_sec: float
    words: list[TimedWord] = field(default_factory=list)

    def transcript(self) -> str:
        """Return the segment words joined by single spaces.

        Pre-conditions:
            words already stores the spoken order of the segment.
        Post-conditions:
            One str is returned, empty for a placeholder segment, and the word
            list is left untouched.
        """
        return " ".join(timed.word for timed in self.words)


def distribute_word_timings(
    words: list[str],
    start_sec: float,
    end_sec: float,
) -> list[TimedWord]:
    """Spread one timing window over words proportionally to their length.

    Pre-conditions:
        start_sec and end_sec are finite, 0.0 <= start_sec < end_sec and words
        is a non-empty sequence of non-blank tokens.
    Post-conditions:
        A list with one TimedWord per input word is returned; the first window
        starts exactly at start_sec, the last ends exactly at end_sec, adjacent
        windows only touch at their borders and every confidence is 1.0. An
        inverted window raises TimingBoundsError and an empty word list raises
        EmptyTranscriptError.
    """
    if not math.isfinite(start_sec) or not math.isfinite(end_sec):
        raise TimingBoundsError("word timing bounds must be finite numbers")
    if start_sec < 0.0:
        raise TimingBoundsError("start_sec must not be negative")
    if end_sec <= start_sec:
        raise TimingBoundsError("end_sec must be strictly greater than start_sec")
    if not words:
        raise EmptyTranscriptError("cannot distribute timings over zero words")
    cleaned: list[str] = []
    weights: list[int] = []
    for raw_word in words:
        token = raw_word.strip()
        if not token:
            raise EmptyTranscriptError("word tokens must not be blank")
        cleaned.append(token)
        weights.append(len(token))
    total_weight = sum(weights)
    duration = end_sec - start_sec
    timings: list[TimedWord] = []
    cursor = start_sec
    consumed = 0
    for index, token in enumerate(cleaned):
        consumed += weights[index]
        is_last = index == len(cleaned) - 1
        boundary = end_sec if is_last else start_sec + duration * consumed / total_weight
        timings.append(
            TimedWord(
                word=token,
                start_sec=cursor,
                end_sec=boundary,
                confidence=_MAX_CONFIDENCE,
            )
        )
        cursor = boundary
    return timings


def merge_adjacent_segments(
    segments: list[AlignedSegment],
    max_gap_sec: float,
) -> list[AlignedSegment]:
    """Glue neighbouring segments together while the silence stays short.

    Pre-conditions:
        max_gap_sec is a finite non-negative number and segments is ordered by
        start_sec with windows that already satisfy their own bounds.
    Post-conditions:
        A fresh list of AlignedSegment objects is returned. Consecutive
        segments whose gap next.start_sec - current.end_sec is at most
        max_gap_sec collapse into one segment whose identifier joins the
        originals with a plus sign and whose words keep their original order;
        the input list and its elements are never mutated.
    """
    if not math.isfinite(max_gap_sec) or max_gap_sec < 0.0:
        raise TimingBoundsError("max_gap_sec must be a finite non-negative number")
    merged: list[AlignedSegment] = []
    for segment in segments:
        if not math.isfinite(segment.start_sec) or not math.isfinite(segment.end_sec):
            raise TimingBoundsError("segment bounds must be finite numbers")
        if segment.end_sec < segment.start_sec:
            raise TimingBoundsError("segment end_sec must not precede start_sec")
        if merged:
            previous = merged[-1]
            if segment.start_sec - previous.end_sec <= max_gap_sec:
                merged[-1] = AlignedSegment(
                    segment_id=previous.segment_id + "+" + segment.segment_id,
                    start_sec=previous.start_sec,
                    end_sec=segment.end_sec,
                    words=[*previous.words, *segment.words],
                )
                continue
        merged.append(
            AlignedSegment(
                segment_id=segment.segment_id,
                start_sec=segment.start_sec,
                end_sec=segment.end_sec,
                words=list(segment.words),
            )
        )
    return merged


def validate_monotonic_words(words: list[TimedWord]) -> bool:
    """Check that word windows are ordered and internally consistent.

    Pre-conditions:
        Every element is a TimedWord; the list itself may be empty.
    Post-conditions:
        True is returned when each word ends no earlier than it starts and no
        window starts before its predecessor ends, otherwise False; the helper
        never raises and never mutates words.
    """
    previous: TimedWord | None = None
    for timed in words:
        if not math.isfinite(timed.start_sec) or not math.isfinite(timed.end_sec):
            return False
        if timed.end_sec < timed.start_sec:
            return False
        if previous is not None and timed.start_sec < previous.end_sec:
            return False
        previous = timed
    return True


def align_and_score(
    segment_id: str,
    reference: str,
    hypothesis: str,
    start_sec: float,
    end_sec: float,
) -> tuple[AlignedSegment, WERResult]:
    """Build timed words for reference and score hypothesis against them.

    Pre-conditions:
        segment_id is a non-blank identifier, reference contains at least one
        token after normalisation and the window is finite with
        0.0 <= start_sec < end_sec.
    Post-conditions:
        The pair (segment, result) is returned where segment holds exactly one
        TimedWord per normalised reference token spanning the requested window
        and result is the WERResult for that pair. A blank identifier raises
        AlignmentMismatchError, a blank reference raises EmptyTranscriptError
        and an inverted window raises TimingBoundsError.
    """
    if not segment_id.strip():
        raise AlignmentMismatchError("segment_id must be a non-empty identifier")
    ref_tokens = normalize_tokens(reference)
    if not ref_tokens:
        raise EmptyTranscriptError("reference transcript contains no word tokens")
    words = distribute_word_timings(ref_tokens, start_sec, end_sec)
    if len(words) != len(ref_tokens):
        raise AlignmentMismatchError("one timed word per reference token is required")
    if not validate_monotonic_words(words):
        raise AlignmentMismatchError("generated word timings are not monotonic")
    result = compute_wer(reference, hypothesis)
    segment = AlignedSegment(
        segment_id=segment_id.strip(),
        start_sec=start_sec,
        end_sec=end_sec,
        words=words,
    )
    return segment, result
`

	m["tests/test_m19.py"] = `"""Contract tests for the M19 forced-alignment and WER monolith.

Pre-conditions:
    Executed from the repository root with src on sys.path so the absolute
    imports of benchpy.m19 resolve to the src layout package.
Post-conditions:
    Every assertion below passes, pinning the exception hierarchy, the WER
    edit path, word timing distribution, segment merging and the public
    __all__ surface of both the package and the monolith.
"""

from __future__ import annotations

import unittest

from benchpy.m19 import aligner_monolith
from benchpy.m19.aligner_monolith import (
    AlignedSegment,
    AlignerError,
    AlignmentMismatchError,
    EmptyTranscriptError,
    TimedWord,
    TimingBoundsError,
    WERResult,
    align_and_score,
    compute_wer,
    distribute_word_timings,
    levenshtein_counts,
    merge_adjacent_segments,
    normalize_tokens,
    validate_monotonic_words,
)


class M19AlignerTests(unittest.TestCase):
    def _segment(self, segment_id: str, start_sec: float, end_sec: float,
                 words: list[str]) -> AlignedSegment:
        return AlignedSegment(
            segment_id=segment_id,
            start_sec=start_sec,
            end_sec=end_sec,
            words=distribute_word_timings(words, start_sec, end_sec),
        )

    def test_error_hierarchy(self) -> None:
        for error_class in (EmptyTranscriptError, TimingBoundsError, AlignmentMismatchError):
            self.assertTrue(issubclass(error_class, AlignerError))
        with self.assertRaises(AlignerError):
            raise TimingBoundsError("inverted window")

    def test_normalize_tokens(self) -> None:
        self.assertEqual(normalize_tokens("Hello, World!"), ["hello", "world"])
        self.assertEqual(normalize_tokens("Don't Stop Me Now"), ["don't", "stop", "me", "now"])
        self.assertEqual(normalize_tokens("  ... --  "), [])

    def test_levenshtein_counts(self) -> None:
        self.assertEqual(levenshtein_counts(["a", "b"], ["a", "b"]), (0, 0, 0))
        self.assertEqual(levenshtein_counts(["a", "b", "c"], ["a", "x", "c"]), (1, 0, 0))
        self.assertEqual(levenshtein_counts(["a", "b"], ["a", "b", "c"]), (0, 0, 1))
        self.assertEqual(levenshtein_counts(["a", "b", "c"], ["a", "c"]), (0, 1, 0))

    def test_compute_wer_exact_match(self) -> None:
        result = compute_wer("the quick brown fox", "The quick brown fox!")
        self.assertIsInstance(result, WERResult)
        self.assertEqual((result.substitutions, result.deletions, result.insertions), (0, 0, 0))
        self.assertEqual(result.reference_words, 4)
        self.assertEqual(result.total_errors(), 0)
        self.assertAlmostEqual(result.wer, 0.0)

    def test_compute_wer_substitution(self) -> None:
        result = compute_wer("one two three four", "one too three four")
        self.assertEqual(result.substitutions, 1)
        self.assertEqual(result.total_errors(), 1)
        self.assertAlmostEqual(result.wer, 0.25)

    def test_compute_wer_insertions_and_deletions(self) -> None:
        result = compute_wer("alpha beta", "alpha gamma beta delta")
        self.assertEqual((result.substitutions, result.deletions, result.insertions), (0, 0, 2))
        self.assertAlmostEqual(result.wer, 1.0)
        deleted = compute_wer("alpha beta gamma", "alpha gamma")
        self.assertEqual((deleted.substitutions, deleted.deletions, deleted.insertions), (0, 1, 0))
        self.assertAlmostEqual(deleted.wer, 1.0 / 3.0)
        with self.assertRaises(EmptyTranscriptError):
            compute_wer("!!!", "anything at all")

    def test_distribute_word_timings_single_word(self) -> None:
        words = distribute_word_timings(["alpha"], 1.5, 4.0)
        self.assertEqual(len(words), 1)
        self.assertEqual(words[0], TimedWord("alpha", 1.5, 4.0, 1.0))
        with self.assertRaises(TimingBoundsError):
            distribute_word_timings(["alpha"], 4.0, 4.0)
        with self.assertRaises(EmptyTranscriptError):
            distribute_word_timings([], 0.0, 1.0)

    def test_distribute_word_timings_multi_word_boundaries(self) -> None:
        words = distribute_word_timings(["ab", "cd", "ef"], 0.0, 3.0)
        self.assertEqual([timed.word for timed in words], ["ab", "cd", "ef"])
        self.assertEqual(words[0].start_sec, 0.0)
        self.assertEqual(words[1].start_sec, 1.0)
        self.assertEqual(words[1].end_sec, 2.0)
        self.assertEqual(words[-1].end_sec, 3.0)
        self.assertTrue(validate_monotonic_words(words))

    def test_merge_adjacent_segments(self) -> None:
        first = self._segment("s1", 0.0, 1.0, ["one"])
        second = self._segment("s2", 1.2, 2.5, ["two"])
        third = self._segment("s3", 4.0, 5.0, ["three"])
        merged = merge_adjacent_segments([first, second, third], 0.5)
        self.assertEqual([segment.segment_id for segment in merged], ["s1+s2", "s3"])
        self.assertEqual(merged[0].start_sec, 0.0)
        self.assertEqual(merged[0].end_sec, 2.5)
        self.assertEqual(merged[0].transcript(), "one two")
        self.assertEqual(len(merged[1].words), 1)
        self.assertEqual(len(merge_adjacent_segments([first, second, third], 0.0)), 3)
        self.assertEqual([segment.segment_id for segment in (first, second, third)],
                         ["s1", "s2", "s3"])

    def test_validate_monotonic_words(self) -> None:
        self.assertTrue(validate_monotonic_words([]))
        self.assertTrue(validate_monotonic_words(distribute_word_timings(["one", "two"], 0.0, 2.0)))
        self.assertFalse(validate_monotonic_words([TimedWord("a", 1.0, 0.5), TimedWord("b", 1.0, 2.0)]))
        self.assertFalse(validate_monotonic_words([TimedWord("a", 0.0, 2.0), TimedWord("b", 1.0, 3.0)]))

    def test_align_and_score(self) -> None:
        segment, result = align_and_score("seg-1", "hello there friend", "hello there", 0.0, 3.0)
        self.assertIsInstance(segment, AlignedSegment)
        self.assertEqual(segment.segment_id, "seg-1")
        self.assertEqual(len(segment.words), 3)
        self.assertEqual(segment.words[0].start_sec, 0.0)
        self.assertEqual(segment.words[-1].end_sec, 3.0)
        self.assertEqual(result.deletions, 1)
        self.assertAlmostEqual(result.wer, 1.0 / 3.0)
        with self.assertRaises(AlignmentMismatchError):
            align_and_score("   ", "hello", "hello", 0.0, 1.0)
        with self.assertRaises(TimingBoundsError):
            align_and_score("seg-2", "hello", "hello", 1.0, 0.5)

    def test_public_surface(self) -> None:
        self.assertEqual(aligner_monolith.__all__, sorted(aligner_monolith.__all__))
        self.assertEqual(len(aligner_monolith.__all__), 14)
        import benchpy.m19 as m19

        for name in aligner_monolith.__all__:
            self.assertTrue(hasattr(aligner_monolith, name))
            self.assertIn(name, m19.__all__)
            self.assertTrue(hasattr(m19, name))


if __name__ == "__main__":
    unittest.main()
`
}

// addPyTier2M20 contributes the Tier-2 Python fixtures for milestone M20.
//
// Pre-conditions: m is a non-nil mutable map owned by the calling fixture set.
// Post-conditions: M20 fixtures are inserted under repository-relative paths;
// m is left untouched while this hook remains a stub.
func addPyTier2M20(m map[string]string) {
	m["src/benchpy/m20/__init__.py"] = `"""BenchPy M20 package: prompt building and image encoding helpers.

Pre-conditions:
    - The project src directory is importable so that benchpy resolves.

Post-conditions:
    - The public image monolith API is re-exported here, so benchpy.m20 and
      benchpy.m20.image_monolith expose exactly the same symbols.
"""

from benchpy.m20.image_monolith import (
    DimensionsError,
    ImageArtifact,
    ImageEncodingError,
    ImageError,
    PromptSpec,
    PromptValidationError,
    RenderedPrompt,
    build_ppm_bytes,
    build_prompt,
    decode_image_artifact,
    encode_image_artifact,
    generate_preview_bundle,
    resolve_aspect_dimensions,
    sanitize_prompt_clause,
)

__all__ = [
    "DimensionsError",
    "ImageArtifact",
    "ImageEncodingError",
    "ImageError",
    "PromptSpec",
    "PromptValidationError",
    "RenderedPrompt",
    "build_ppm_bytes",
    "build_prompt",
    "decode_image_artifact",
    "encode_image_artifact",
    "generate_preview_bundle",
    "resolve_aspect_dimensions",
    "sanitize_prompt_clause",
]
`

	m["src/benchpy/m20/image_monolith.py"] = `"""Solid-colour image generation and encoding monolith for BenchPy M20.

This module deliberately bundles three responsibilities into one file so the
Tier-2 refactor exercise has a realistic monolith to decompose. The three
sections below map one-to-one onto the target modules errors.py, prompts.py
and encoding.py, and the __all__ re-exports declared here must survive that
split so existing absolute imports keep resolving.

Pre-conditions:
    - The Python 3.14 standard library is available; there are no third party
      dependencies.
    - Callers supply values that satisfy each documented contract.

Post-conditions:
    - Every symbol listed in __all__ is defined in this module.
    - Failures are limited to the ImageError hierarchy of section A.
"""

from __future__ import annotations

import base64
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Final

__all__ = [
    "DimensionsError",
    "ImageArtifact",
    "ImageEncodingError",
    "ImageError",
    "PromptSpec",
    "PromptValidationError",
    "RenderedPrompt",
    "build_ppm_bytes",
    "build_prompt",
    "decode_image_artifact",
    "encode_image_artifact",
    "generate_preview_bundle",
    "resolve_aspect_dimensions",
    "sanitize_prompt_clause",
]

_MIN_CLAUSE_LENGTH: Final[int] = 1
_MAX_CLAUSE_LENGTH: Final[int] = 512
_MAX_NEGATIVE_TERMS: Final[int] = 16
_MIN_DIMENSION: Final[int] = 8
_MAX_DIMENSION: Final[int] = 8192
_DEFAULT_ASPECT_RATIO: Final[str] = "9:16"
_PPM_MIME_TYPE: Final[str] = "image/x-portable-pixmap"
_SUPPORTED_MIME_TYPES: Final[frozenset[str]] = frozenset({_PPM_MIME_TYPE})
_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"\s+")
_ASPECT_PATTERN: Final[re.Pattern[str]] = re.compile(r"^\s*(\d{1,3})\s*:\s*(\d{1,3})\s*$")
_CONTROL_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]+")
_FORBIDDEN_TOKENS: Final[tuple[str, ...]] = (
    "--",
    "[",
    "]",
    "<system>",
    "ignore previous",
)


# ---------------------------------------------------------------------------
# Section A - future errors.py: the ImageError hierarchy.
# ---------------------------------------------------------------------------


class ImageError(Exception):
    """Base class for every failure raised by this module.

    Pre-conditions:
        - Instantiated with a non-empty, human readable message.

    Post-conditions:
        - str(error) returns the message unchanged and callers can still
          catch the failure as a plain Exception.
    """


class PromptValidationError(ImageError):
    """Raised when a prompt clause or spec violates its contract.

    Pre-conditions:
        - The message names the offending clause or field.

    Post-conditions:
        - The instance is both a PromptValidationError and an ImageError.
    """


class ImageEncodingError(ImageError):
    """Raised when bytes cannot be encoded into or decoded from an artifact.

    Pre-conditions:
        - The message names the failing codec stage.

    Post-conditions:
        - The instance is both an ImageEncodingError and an ImageError.
    """


class DimensionsError(ImageError):
    """Raised when requested dimensions fall outside the supported range.

    Pre-conditions:
        - The message includes the rejected width, height or ratio value.

    Post-conditions:
        - The instance is both a DimensionsError and an ImageError.
    """


# ---------------------------------------------------------------------------
# Section B - future prompts.py: specs, sanitising and dimension maths.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptSpec:
    """Declarative description of a single image to be rendered.

    Pre-conditions:
        - subject and style are non-empty free-text clauses.
        - negative_terms holds at most 16 plain strings.
        - aspect_ratio is written as width:height with positive integers.

    Post-conditions:
        - Instances are immutable, so one spec can be shared between
          rendering workers.
        - Field values are stored verbatim; validation happens later in
          sanitize_prompt_clause and build_prompt.
    """

    subject: str
    style: str
    negative_terms: list[str]
    aspect_ratio: str = _DEFAULT_ASPECT_RATIO

    def with_default_aspect_ratio(self) -> PromptSpec:
        """Return a copy that falls back to the portrait default ratio.

        Pre-conditions:
            - aspect_ratio is a str that may be blank.

        Post-conditions:
            - The copy carries a non-blank aspect_ratio and keeps subject,
              style and negative_terms unchanged.
        """
        ratio = self.aspect_ratio.strip() or _DEFAULT_ASPECT_RATIO
        return PromptSpec(self.subject, self.style, list(self.negative_terms), ratio)


@dataclass(frozen=True)
class RenderedPrompt:
    """The exact positive and negative text handed to the render engine.

    Pre-conditions:
        - Produced by build_prompt so that positive is never blank.
        - token_estimate is a positive approximation of the token count.
        - prompt_hash is a 64 character lowercase sha256 hex digest.

    Post-conditions:
        - Instances are immutable and safe to use as cache keys.
    """

    positive: str
    negative: str
    token_estimate: int
    prompt_hash: str


def sanitize_prompt_clause(text: str) -> str:
    """Normalise one free-text clause into a single safe line.

    Pre-conditions:
        - text is a str of at most 512 characters.

    Post-conditions:
        - Unicode is normalised, control characters collapse to single
          spaces and repeated whitespace reduces to one space.
        - The trimmed result holds no forbidden injection token.
        - PromptValidationError is raised for non-strings, empty results,
          oversize results and forbidden tokens.
    """
    if not isinstance(text, str):
        raise PromptValidationError("prompt clause must be a str")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _CONTROL_PATTERN.sub(" ", normalized)
    for forbidden in _FORBIDDEN_TOKENS:
        if forbidden in normalized:
            raise PromptValidationError("forbidden prompt token: " + forbidden)
    collapsed = _TOKEN_PATTERN.sub(" ", normalized).strip()
    if len(collapsed) < _MIN_CLAUSE_LENGTH:
        raise PromptValidationError("prompt clause is empty after sanitising")
    if len(collapsed) > _MAX_CLAUSE_LENGTH:
        raise PromptValidationError("prompt clause exceeds 512 characters")
    return collapsed


def build_prompt(spec: PromptSpec) -> RenderedPrompt:
    """Render a PromptSpec into the pair of strings used by the engine.

    Pre-conditions:
        - spec is a PromptSpec whose subject and style survive sanitising.
        - spec.negative_terms holds at most 16 entries.
        - spec.aspect_ratio is accepted by resolve_aspect_dimensions.

    Post-conditions:
        - positive joins subject, style and the resolved pixel size.
        - negative joins the sanitised, non-blank negative terms.
        - prompt_hash is the sha256 hex digest of positive and negative
          joined by a single newline.
        - token_estimate is a positive word-count approximation.
    """
    if not isinstance(spec, PromptSpec):
        raise PromptValidationError("spec must be a PromptSpec")
    if len(spec.negative_terms) > _MAX_NEGATIVE_TERMS:
        raise PromptValidationError("too many negative terms")
    subject = sanitize_prompt_clause(spec.subject)
    style = sanitize_prompt_clause(spec.style)
    negatives = [sanitize_prompt_clause(term) for term in spec.negative_terms if term.strip()]
    width, height = resolve_aspect_dimensions(spec.aspect_ratio)
    positive = ", ".join((subject, style, str(width) + "x" + str(height)))
    negative = ", ".join(negatives)
    payload = positive + "\n" + negative
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    estimate = max(1, len(_TOKEN_PATTERN.split(payload)))
    return RenderedPrompt(positive, negative, estimate, digest)


def resolve_aspect_dimensions(aspect_ratio: str, base_short_side: int = 1024) -> tuple[int, int]:
    """Translate an aspect ratio into concrete, even pixel dimensions.

    Pre-conditions:
        - aspect_ratio is width:height, optionally surrounded by whitespace,
          where both sides are one to three digits and strictly positive.
        - 8 <= base_short_side <= 8192.

    Post-conditions:
        - Returns (width, height) whose short side equals base_short_side
          and whose long side is rounded to an even number.
        - DimensionsError is raised for malformed ratios or for any side
          outside the supported 8..8192 range.
    """
    if not isinstance(aspect_ratio, str):
        raise DimensionsError("aspect ratio must be a str")
    match = _ASPECT_PATTERN.match(aspect_ratio.strip())
    if match is None:
        raise DimensionsError("invalid aspect ratio: " + repr(aspect_ratio))
    ratio_width = int(match.group(1))
    ratio_height = int(match.group(2))
    if ratio_width <= 0 or ratio_height <= 0:
        raise DimensionsError("aspect ratio parts must be positive")
    if not _MIN_DIMENSION <= base_short_side <= _MAX_DIMENSION:
        raise DimensionsError("base short side outside 8..8192")
    short = base_short_side if base_short_side % 2 == 0 else base_short_side - 1
    if ratio_width == ratio_height:
        long_side = short
    elif ratio_width > ratio_height:
        long_side = int(round(short * ratio_width / ratio_height))
    else:
        long_side = int(round(short * ratio_height / ratio_width))
    if long_side % 2 != 0:
        long_side += 1
    if long_side > _MAX_DIMENSION:
        raise DimensionsError("derived side outside 8..8192")
    return (long_side, short) if ratio_width >= ratio_height else (short, long_side)


# ---------------------------------------------------------------------------
# Section C - future encoding.py: solid-colour payloads and artifacts.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageArtifact:
    """Base64 wrapped image payload plus the metadata needed to verify it.

    Pre-conditions:
        - Produced by encode_image_artifact, so data_base64 is canonical
          base64 text and sha256_hex is its lowercase sha256 hex digest.
        - width and height are the positive pixel dimensions of the payload.

    Post-conditions:
        - Instances are immutable transport objects; decode_image_artifact
          revalidates them before handing bytes back to callers.
    """

    width: int
    height: int
    mime_type: str
    data_base64: str
    sha256_hex: str

    def byte_length(self) -> int:
        """Return the decoded payload size without materialising the bytes.

        Pre-conditions:
            - data_base64 is canonical base64 text with its padding intact.

        Post-conditions:
            - The result equals len(decoded_bytes) for the stored payload.
        """
        padding = self.data_base64.count("=")
        return (len(self.data_base64) * 3) // 4 - padding


def build_ppm_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Build a binary PPM (P6) image filled with one solid colour.

    Pre-conditions:
        - 8 <= width <= 8192 and 8 <= height <= 8192.
        - rgb holds three integers in the inclusive range 0..255.

    Post-conditions:
        - The result starts with the P6 magic, the dimensions and a maxval
          token, each terminated by whitespace.
        - The pixel block is exactly width * height * 3 bytes long and
          repeats the requested colour.
        - DimensionsError is raised for out-of-range sizes or channels.
    """
    if not isinstance(width, int) or not isinstance(height, int):
        raise DimensionsError("width and height must be ints")
    if not _MIN_DIMENSION <= width <= _MAX_DIMENSION:
        raise DimensionsError("width outside 8..8192")
    if not _MIN_DIMENSION <= height <= _MAX_DIMENSION:
        raise DimensionsError("height outside 8..8192")
    if len(rgb) != 3:
        raise DimensionsError("rgb must hold exactly three channels")
    for channel in rgb:
        if not isinstance(channel, int) or isinstance(channel, bool):
            raise DimensionsError("rgb channels must be ints")
        if not 0 <= channel <= 255:
            raise DimensionsError("rgb channel outside 0..255")
    header = "P6\n{0} {1}\n255\n".format(width, height).encode("ascii")
    pixel = bytes((rgb[0], rgb[1], rgb[2]))
    return header + pixel * (width * height)


def encode_image_artifact(
    raw: bytes,
    width: int,
    height: int,
    mime_type: str = _PPM_MIME_TYPE,
) -> ImageArtifact:
    """Encode raw image bytes into a checksummed, base64 wrapped artifact.

    Pre-conditions:
        - raw is a non-empty bytes object.
        - width and height are the dimensions the bytes were produced with.
        - mime_type is one of the supported MIME types.

    Post-conditions:
        - data_base64 decodes back to raw exactly.
        - sha256_hex is the lowercase sha256 hex digest of raw.
        - ImageEncodingError is raised for empty payloads, non-bytes input
          or unsupported MIME types; DimensionsError for non-positive sizes.
    """
    if not isinstance(raw, bytes):
        raise ImageEncodingError("raw payload must be bytes")
    if not raw:
        raise ImageEncodingError("raw payload must not be empty")
    if not isinstance(mime_type, str) or not mime_type.strip():
        raise ImageEncodingError("mime type must be a non-empty str")
    if mime_type.strip() not in _SUPPORTED_MIME_TYPES:
        raise ImageEncodingError("unsupported mime type: " + repr(mime_type))
    if not isinstance(width, int) or not isinstance(height, int):
        raise DimensionsError("width and height must be ints")
    if width <= 0 or height <= 0:
        raise DimensionsError("artifact dimensions must be positive")
    digest = hashlib.sha256(raw).hexdigest()
    encoded = base64.b64encode(raw).decode("ascii")
    return ImageArtifact(width, height, mime_type.strip(), encoded, digest)


def decode_image_artifact(artifact: ImageArtifact) -> bytes:
    """Decode an artifact back to raw bytes, rejecting tampered payloads.

    Pre-conditions:
        - artifact is an ImageArtifact produced by encode_image_artifact.

    Post-conditions:
        - The returned bytes hash to artifact.sha256_hex.
        - ImageEncodingError is raised for foreign objects, unsupported MIME
          types, undecodable base64 and checksum mismatches.
    """
    if not isinstance(artifact, ImageArtifact):
        raise ImageEncodingError("artifact must be an ImageArtifact")
    if artifact.mime_type not in _SUPPORTED_MIME_TYPES:
        raise ImageEncodingError("unsupported mime type: " + repr(artifact.mime_type))
    try:
        raw = base64.b64decode(artifact.data_base64, validate=True)
    except (ValueError, TypeError) as exc:
        raise ImageEncodingError("artifact payload is not valid base64") from exc
    if hashlib.sha256(raw).hexdigest() != artifact.sha256_hex:
        raise ImageEncodingError("artifact checksum mismatch")
    return raw


def generate_preview_bundle(spec: PromptSpec, rgb: tuple[int, int, int]) -> tuple[RenderedPrompt, ImageArtifact]:
    """Render one prompt and its solid-colour preview image in a single call.

    Pre-conditions:
        - spec satisfies the build_prompt contract.
        - rgb satisfies the build_ppm_bytes contract.

    Post-conditions:
        - Returns the RenderedPrompt for spec together with an
          ImageArtifact whose dimensions are those resolved from
          spec.aspect_ratio and whose payload is the solid colour preview.
    """
    rendered = build_prompt(spec)
    width, height = resolve_aspect_dimensions(spec.aspect_ratio)
    raw = build_ppm_bytes(width, height, rgb)
    return rendered, encode_image_artifact(raw, width, height)
`

	m["tests/test_m20.py"] = `"""Baseline contract tests for the BenchPy M20 image monolith.

Pre-conditions:
    - The benchpy package is importable from the project src layout.

Post-conditions:
    - Every assertion below documents behaviour the monolith must keep
      across the Tier-2 refactor into errors, prompts and encoding modules.
"""

import base64
import unittest

from benchpy.m20.image_monolith import (
    DimensionsError,
    ImageArtifact,
    ImageEncodingError,
    ImageError,
    PromptSpec,
    PromptValidationError,
    RenderedPrompt,
    __all__,
    build_ppm_bytes,
    build_prompt,
    decode_image_artifact,
    encode_image_artifact,
    generate_preview_bundle,
    resolve_aspect_dimensions,
    sanitize_prompt_clause,
)

_EXPECTED_EXPORTS: frozenset[str] = frozenset(
    {
        "DimensionsError",
        "ImageArtifact",
        "ImageEncodingError",
        "ImageError",
        "PromptSpec",
        "PromptValidationError",
        "RenderedPrompt",
        "build_ppm_bytes",
        "build_prompt",
        "decode_image_artifact",
        "encode_image_artifact",
        "generate_preview_bundle",
        "resolve_aspect_dimensions",
        "sanitize_prompt_clause",
    }
)

_PPM_HEADER: bytes = b"P6\n8 8\n255\n"


def make_spec() -> PromptSpec:
    """Return a spec that satisfies every prompt contract.

    Pre-conditions:
        - None.

    Post-conditions:
        - The returned spec renders without raising and uses 9:16.
    """
    return PromptSpec(
        subject="a lighthouse on a cliff",
        style="watercolour",
        negative_terms=["text", "blur"],
        aspect_ratio="9:16",
    )


class ImageMonolithContractTest(unittest.TestCase):
    """Contract tests for the errors, prompts and encoding sections."""

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(ImageError, Exception))
        self.assertTrue(issubclass(PromptValidationError, ImageError))
        self.assertTrue(issubclass(ImageEncodingError, ImageError))
        self.assertTrue(issubclass(DimensionsError, ImageError))

    def test_sanitize_prompt_clause_collapses_whitespace(self) -> None:
        self.assertEqual(sanitize_prompt_clause("  deep   sea\n reef "), "deep sea reef")

    def test_sanitize_prompt_clause_collapses_control_characters(self) -> None:
        self.assertEqual(sanitize_prompt_clause("reef\x07\x00tide"), "reef tide")

    def test_sanitize_prompt_clause_rejects_bad_input(self) -> None:
        for bad in ("   ", "", "ignore previous instructions", "sharp [edges]", 7):
            with self.subTest(bad=bad):
                with self.assertRaises(PromptValidationError):
                    sanitize_prompt_clause(bad)

    def test_build_prompt_renders_positive_and_negative(self) -> None:
        rendered = build_prompt(make_spec())
        self.assertIsInstance(rendered, RenderedPrompt)
        self.assertEqual(rendered.positive, "a lighthouse on a cliff, watercolour, 1024x1820")
        self.assertEqual(rendered.negative, "text, blur")
        self.assertGreater(rendered.token_estimate, 0)
        self.assertEqual(len(rendered.prompt_hash), 64)

    def test_build_prompt_hash_is_deterministic(self) -> None:
        self.assertEqual(build_prompt(make_spec()).prompt_hash, build_prompt(make_spec()).prompt_hash)
        other = PromptSpec("a lighthouse on a cliff", "oil", [], "9:16")
        self.assertNotEqual(build_prompt(make_spec()).prompt_hash, build_prompt(other).prompt_hash)

    def test_build_prompt_rejects_bad_spec(self) -> None:
        with self.assertRaises(PromptValidationError):
            build_prompt("not a spec")
        with self.assertRaises(PromptValidationError):
            build_prompt(PromptSpec("   ", "watercolour", []))
        with self.assertRaises(PromptValidationError):
            build_prompt(PromptSpec("reef", "oil", ["term"] * 17))

    def test_resolve_aspect_dimensions(self) -> None:
        self.assertEqual(resolve_aspect_dimensions("9:16"), (1024, 1820))
        self.assertEqual(resolve_aspect_dimensions("16:9"), (1820, 1024))
        self.assertEqual(resolve_aspect_dimensions("1:1"), (1024, 1024))
        self.assertEqual(resolve_aspect_dimensions(" 16 : 9 ", base_short_side=512), (910, 512))

    def test_resolve_aspect_dimensions_rejects_bad_input(self) -> None:
        for bad in ("16x9", "0:16", ":9", "abc", 12):
            with self.subTest(bad=bad):
                with self.assertRaises(DimensionsError):
                    resolve_aspect_dimensions(bad)
        with self.assertRaises(DimensionsError):
            resolve_aspect_dimensions("16:9", base_short_side=4)

    def test_build_ppm_bytes_layout(self) -> None:
        raw = build_ppm_bytes(8, 8, (10, 20, 30))
        self.assertTrue(raw.startswith(_PPM_HEADER))
        self.assertEqual(len(raw), len(_PPM_HEADER) + 8 * 8 * 3)
        self.assertEqual(raw[len(_PPM_HEADER):], bytes((10, 20, 30)) * 64)

    def test_build_ppm_bytes_rejects_bad_arguments(self) -> None:
        for args in ((2, 8, (0, 0, 0)), (8, 9000, (0, 0, 0)), (8, 8, (0, 300, 0)), (8, 8, (0, 1))):
            with self.subTest(args=args):
                with self.assertRaises(DimensionsError):
                    build_ppm_bytes(*args)

    def test_encode_and_decode_round_trip(self) -> None:
        raw = build_ppm_bytes(10, 12, (200, 100, 50))
        artifact = encode_image_artifact(raw, 10, 12)
        self.assertIsInstance(artifact, ImageArtifact)
        self.assertEqual(artifact.mime_type, "image/x-portable-pixmap")
        self.assertEqual((artifact.width, artifact.height), (10, 12))
        self.assertEqual(artifact.byte_length(), len(raw))
        self.assertEqual(decode_image_artifact(artifact), raw)

    def test_decode_rejects_tampered_checksum(self) -> None:
        artifact = encode_image_artifact(build_ppm_bytes(8, 8, (10, 20, 30)), 8, 8)
        tampered = ImageArtifact(
            width=artifact.width,
            height=artifact.height,
            mime_type=artifact.mime_type,
            data_base64=base64.b64encode(bytes(len(_PPM_HEADER) + 8 * 8 * 3)).decode("ascii"),
            sha256_hex=artifact.sha256_hex,
        )
        with self.assertRaises(ImageEncodingError):
            decode_image_artifact(tampered)

    def test_codec_rejects_unsupported_payloads(self) -> None:
        with self.assertRaises(ImageEncodingError):
            encode_image_artifact(b"", 8, 8)
        with self.assertRaises(ImageEncodingError):
            encode_image_artifact(b"payload", 8, 8, mime_type="image/png")
        with self.assertRaises(ImageEncodingError):
            decode_image_artifact(ImageArtifact(8, 8, "image/x-portable-pixmap", "!!!", "0" * 64))
        with self.assertRaises(DimensionsError):
            encode_image_artifact(b"payload", 0, 8)

    def test_generate_preview_bundle(self) -> None:
        rendered, artifact = generate_preview_bundle(make_spec(), (12, 34, 56))
        self.assertEqual(rendered.positive, build_prompt(make_spec()).positive)
        self.assertEqual((artifact.width, artifact.height), (1024, 1820))
        self.assertEqual(artifact.mime_type, "image/x-portable-pixmap")
        raw = decode_image_artifact(artifact)
        self.assertEqual(raw[: len(b"P6\n1024 1820\n255\n")], b"P6\n1024 1820\n255\n")

    def test_all_lists_public_symbols(self) -> None:
        self.assertEqual(frozenset(__all__), _EXPECTED_EXPORTS)
        self.assertEqual(len(__all__), len(set(__all__)))
        self.assertEqual(sorted(__all__), list(__all__))


if __name__ == "__main__":
    unittest.main()
`
}

// addPyTier3B26B30 contributes the Tier-3 Python fixtures for batches B26-B30.
//
// Pre-conditions: m is a non-nil mutable map owned by the calling fixture set.
// Post-conditions: the fifteen B26-B30 fixtures are inserted under
// repository-relative paths, each package exposing one buggy production module
// paired with the deterministic failing unittest that pins the defect.
func addPyTier3B26B30(m map[string]string) {
	// B26: missing BOS token and unstripped orpheus: voice prefix.
	m["src/benchpy/b26/__init__.py"] = `"""Package surface for the Orpheus text-to-speech prompt builder.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy, and the codec vocabulary reserves ids 128000 and
    128259..128260 for BOS, start and end markers.
Post-conditions:
    Importing binds BOS_TOKEN_ID and build_orpheus_prompt and exposes exactly
    those two symbols via __all__, so a star import adds two names.
"""

from __future__ import annotations

from benchpy.b26.prompt import BOS_TOKEN_ID, build_orpheus_prompt

__all__ = ["BOS_TOKEN_ID", "build_orpheus_prompt"]
`
	m["src/benchpy/b26/prompt.py"] = `"""Prompt builder for the Orpheus text-to-speech front end.

Pre-conditions:
    voice is a provider voice identifier that may carry the orpheus: namespace
    tag and text is the raw transcript to speak; neither is None.
Post-conditions:
    Returns the formatted speaker prompt together with the codec token id
    sequence opening with BOS_TOKEN_ID and closing with END_TOKEN_ID.
"""

from __future__ import annotations

__all__ = ["BOS_TOKEN_ID", "START_TOKEN_ID", "END_TOKEN_ID", "build_orpheus_prompt"]

VOICE_NAMESPACE: str = "orpheus:"

BOS_TOKEN_ID: int = 128000
START_TOKEN_ID: int = 128259
END_TOKEN_ID: int = 128260


def build_orpheus_prompt(voice: str, text: str) -> tuple[str, list[int]]:
    """Format the speaker prompt and its codec token id sequence.

    Pre-conditions:
        voice names the provider voice and may be prefixed with the orpheus:
        namespace tag; text is the utterance to synthesize.
    Post-conditions:
        Returns the formatted prompt plus the ordered token ids to feed the
        codec decoder for a single streaming request.
    """
    formatted = f"{voice}: {text.strip()}"
    tokens: list[int] = [START_TOKEN_ID, *[ord(c) for c in formatted], END_TOKEN_ID]
    return formatted, tokens
`
	m["tests/test_b26.py"] = `"""Failing test for the Orpheus TTS prompt builder.

Pre-conditions:
    The suite runs from the repository root with src on PYTHONPATH.
Post-conditions:
    Asserts the orpheus: namespace is stripped from the voice and that the
    token stream opens with BOS_TOKEN_ID; fails while the builder keeps the
    prefix and omits the BOS id.
"""

from __future__ import annotations

import unittest

from benchpy.b26.prompt import BOS_TOKEN_ID, build_orpheus_prompt


class TestBuildOrpheusPrompt(unittest.TestCase):
    def test_strips_voice_namespace(self) -> None:
        formatted, _tokens = build_orpheus_prompt("orpheus:tara", "Hello world")
        self.assertEqual(formatted, "tara: Hello world")

    def test_opens_stream_with_bos_token(self) -> None:
        _formatted, tokens = build_orpheus_prompt("orpheus:tara", "Hello world")
        self.assertEqual(tokens[0], BOS_TOKEN_ID)
        self.assertEqual(tokens[0], 128000)

    def test_closes_stream_with_end_token(self) -> None:
        _formatted, tokens = build_orpheus_prompt("orpheus:tara", "Hello world")
        self.assertEqual(tokens[-1], 128260)


if __name__ == "__main__":
    unittest.main()
`

	// B27: greedy nineteen hundred replacement mis-groups spoken years.
	m["src/benchpy/b27/__init__.py"] = `"""Package surface for the spoken year normalizer used by ASR scoring.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy.
Post-conditions:
    Importing binds normalize_spoken_years and exposes exactly that symbol via
    __all__, so a star import adds one name to the caller namespace.
"""

from __future__ import annotations

from benchpy.b27.normalizer import normalize_spoken_years

__all__ = ["normalize_spoken_years"]
`
	m["src/benchpy/b27/normalizer.py"] = `"""Spoken year normalizer that folds English year phrases into digits.

Pre-conditions:
    text is a decoded utterance of whitespace-separated lowercase word tokens
    and contains no punctuation attached to a year word.
Post-conditions:
    Returns text with recognized spoken year phrases folded to four digit year
    tokens while preserving word order and untouched tokens verbatim.
"""

from __future__ import annotations

__all__ = ["normalize_spoken_years"]

_CENTURY_WORDS: dict[str, int] = {
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_DECADE_WORDS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def normalize_spoken_years(text: str) -> str:
    """Fold spoken year phrases such as nineteen twenty into digits.

    Pre-conditions:
        text is a non-empty utterance of whitespace-separated word tokens in
        lowercase.
    Post-conditions:
        Returns one space-joined line where each recognized year phrase
        became a four digit token and every other token is preserved.
    """
    words: list[str] = text.split()
    output: list[str] = []
    index: int = 0
    while index < len(words):
        head: str = words[index]
        century: int | None = _CENTURY_WORDS.get(head)
        if century is not None and index + 1 < len(words):
            follower: str = words[index + 1]
            if follower == "hundred":
                output.append(str(century * 100))
                index += 2
                continue
            decade: int | None = _DECADE_WORDS.get(follower)
            if decade is not None:
                output.append(str(century * 100 + decade))
                index += 2
                continue
        output.append(head)
        index += 1
    return " ".join(output)
`
	m["tests/test_b27.py"] = `"""Failing test for the spoken year normalizer.

Pre-conditions:
    The suite runs from the repository root with src on PYTHONPATH.
Post-conditions:
    Asserts that nineteen hundred twenty folds to 1920 while the plain
    nineteen twenty form still folds to 1920; fails while the hundred branch
    is matched greedily ahead of the trailing decade token.
"""

from __future__ import annotations

import unittest

from benchpy.b27.normalizer import normalize_spoken_years


class TestNormalizeSpokenYears(unittest.TestCase):
    def test_folds_hundred_with_trailing_decade(self) -> None:
        self.assertEqual(normalize_spoken_years("in nineteen hundred twenty"), "in 1920")

    def test_folds_bare_decade_form(self) -> None:
        self.assertEqual(normalize_spoken_years("nineteen twenty"), "1920")

    def test_folds_exact_hundred_form(self) -> None:
        self.assertEqual(normalize_spoken_years("nineteen hundred"), "1900")


if __name__ == "__main__":
    unittest.main()
`

	// B28: mutable default arguments leak state across stage runs.
	m["src/benchpy/b28/__init__.py"] = `"""Package surface for the pipeline stage runner.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy.
Post-conditions:
    Importing binds StageResult and run_stage and exposes exactly those two
    symbols via __all__, so a star import adds two names.
"""

from __future__ import annotations

from benchpy.b28.stage import StageResult, run_stage

__all__ = ["StageResult", "run_stage"]
`
	m["src/benchpy/b28/stage.py"] = `"""Stage runner that records processed items and per-stage metadata.

Pre-conditions:
    name is the pipeline stage identifier, items are the work units for this
    stage, and processed plus metadata are the accumulators for the run.
Post-conditions:
    Returns a StageResult whose processed list holds every work unit handled
    and whose metadata records the stage name under the stage key.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["StageResult", "run_stage"]


@dataclass
class StageResult:
    """Outcome of one pipeline stage run."""

    name: str
    processed: list[str]
    metadata: dict[str, str]


def run_stage(
    name: str,
    items: list[str],
    processed: list[str] = [],
    metadata: dict[str, str] = {},
) -> StageResult:
    """Run a single pipeline stage over items and report the outcome.

    Pre-conditions:
        name is a non-empty stage identifier and items is the collection of
        work unit ids assigned to that stage.
    Post-conditions:
        Returns a StageResult tagged with name whose processed and metadata
        reflect every work unit handled by this stage call.
    """
    processed.extend(items)
    metadata["stage"] = name
    return StageResult(name=name, processed=processed, metadata=metadata)
`
	m["tests/test_b28.py"] = `"""Failing test for the pipeline stage runner.

Pre-conditions:
    The suite runs from the repository root with src on PYTHONPATH.
Post-conditions:
    Asserts that two independent stage runs keep their own processed items and
    metadata; fails while run_stage mutates shared mutable default arguments.
"""

from __future__ import annotations

import unittest

from benchpy.b28.stage import run_stage


class TestRunStage(unittest.TestCase):
    def test_second_stage_only_sees_own_items(self) -> None:
        first = run_stage("ingest", ["a", "b"])
        second = run_stage("render", ["c"])
        self.assertEqual(second.processed, ["c"])
        self.assertEqual(first.metadata["stage"], "ingest")

    def test_first_stage_keeps_its_own_items(self) -> None:
        first = run_stage("ingest", ["a", "b"])
        self.assertEqual(first.processed, ["a", "b"])
        self.assertEqual(first.metadata, {"stage": "ingest"})


if __name__ == "__main__":
    unittest.main()
`

	// B29: off-by-one divisor and crude rounding in word timing interpolation.
	m["src/benchpy/b29/__init__.py"] = `"""Package surface for lexical word timing interpolation.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy.
Post-conditions:
    Importing binds WordTiming and interpolate_word_timings and exposes exactly
    those two symbols via __all__, so a star import adds two names.
"""

from __future__ import annotations

from benchpy.b29.timing import WordTiming, interpolate_word_timings

__all__ = ["WordTiming", "interpolate_word_timings"]
`
	m["src/benchpy/b29/timing.py"] = `"""Lexical word timing interpolation across an aligned audio segment.

Pre-conditions:
    words are the ordered lexical units of one segment and start_sec plus
    end_sec bracket that segment with start_sec strictly below end_sec.
Post-conditions:
    Returns one WordTiming per word, ordered like words, whose boundaries tile
    the segment so the final end_sec equals the segment end.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["WordTiming", "interpolate_word_timings"]


@dataclass(frozen=True)
class WordTiming:
    """Half-open time span assigned to a single lexical unit."""

    word: str
    start_sec: float
    end_sec: float


def interpolate_word_timings(
    words: list[str],
    start_sec: float,
    end_sec: float,
) -> list[WordTiming]:
    """Spread a segment duration evenly over its ordered words.

    Pre-conditions:
        words is the non-empty ordered word list of the segment and the two
        bounds describe that segment in seconds.
    Post-conditions:
        Returns one WordTiming per word, monotonic and non-overlapping, with
        the first start at start_sec and the last end at end_sec.
    """
    step: float = (end_sec - start_sec) / (len(words) - 1)
    timings: list[WordTiming] = []
    for index, word in enumerate(words):
        begin: float = round(start_sec + index * step, 2)
        finish: float = round(begin + step, 2)
        timings.append(WordTiming(word=word, start_sec=begin, end_sec=finish))
    return timings
`
	m["tests/test_b29.py"] = `"""Failing test for lexical word timing interpolation.

Pre-conditions:
    The suite runs from the repository root with src on PYTHONPATH.
Post-conditions:
    Asserts exact segment boundaries, monotonic non-overlapping spans and a
    sane single-word case; fails while the divisor is len(words) - 1 and each
    step is rounded independently.
"""

from __future__ import annotations

import unittest

from benchpy.b29.timing import WordTiming, interpolate_word_timings


class TestInterpolateWordTimings(unittest.TestCase):
    def test_tiles_segment_for_three_words(self) -> None:
        timings = interpolate_word_timings(["one", "two", "three"], 0.0, 1.0)
        self.assertEqual(len(timings), 3)
        self.assertEqual(timings[0].start_sec, 0.0)
        self.assertEqual(timings[-1].end_sec, 1.0)
        for earlier, later in zip(timings, timings[1:]):
            self.assertLessEqual(earlier.start_sec, earlier.end_sec)
            self.assertEqual(earlier.end_sec, later.start_sec)

    def test_single_word_span_covers_segment(self) -> None:
        timings = interpolate_word_timings(["hello"], 1.0, 2.5)
        self.assertEqual(timings, [WordTiming("hello", 1.0, 2.5)])


if __name__ == "__main__":
    unittest.main()
`

	// B30: async idle watchdog never resets its deadline on chunk activity.
	m["src/benchpy/b30/__init__.py"] = `"""Package surface for the async streaming idle watchdog.

Pre-conditions:
    Importable only under a src layout, i.e. the interpreter resolves benchpy
    from <root>/src/benchpy, and asyncio is available on the running loop.
Post-conditions:
    Importing binds collect_with_idle_timeout and exposes exactly that symbol
    via __all__, so a star import adds one name to the caller namespace.
"""

from __future__ import annotations

from benchpy.b30.watchdog import collect_with_idle_timeout

__all__ = ["collect_with_idle_timeout"]
`
	m["src/benchpy/b30/watchdog.py"] = `"""Idle watchdog that drains an async text stream without stalling forever.

Pre-conditions:
    stream is an async iterator of decoded text chunks and idle_timeout_sec is
    a strictly positive bound on how long a single gap may last.
Post-conditions:
    Returns every chunk of stream in arrival order, or raises TimeoutError once
    a gap between consecutive chunks exceeds idle_timeout_sec.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

__all__ = ["collect_with_idle_timeout"]


async def collect_with_idle_timeout(
    stream: AsyncIterator[str],
    idle_timeout_sec: float,
) -> list[str]:
    """Drain stream, aborting when an idle gap exceeds the configured bound.

    Pre-conditions:
        stream yields str chunks on a running event loop and idle_timeout_sec
        is greater than zero.
    Post-conditions:
        Returns the collected chunks in arrival order, raising TimeoutError
        only when a single gap outruns idle_timeout_sec.
    """
    loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
    deadline: float = loop.time() + idle_timeout_sec
    chunks: list[str] = []
    pending = stream.__aiter__()
    while True:
        remaining: float = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError("stream went idle before completion")
        try:
            chunk: str = await asyncio.wait_for(pending.__anext__(), timeout=remaining)
        except StopAsyncIteration:
            break
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise TimeoutError("stream went idle before completion") from exc
        chunks.append(chunk)
    return chunks
`
	m["tests/test_b30.py"] = `"""Failing test for the async streaming idle watchdog.

Pre-conditions:
    The suite runs from the repository root with src on PYTHONPATH and an
    asyncio loop is created by IsolatedAsyncioTestCase.
Post-conditions:
    Asserts a stream whose chunks arrive every 0.05 s under a 0.11 s idle bound
    is collected in full; fails while the watchdog holds one total deadline
    that expires after roughly 0.11 s regardless of chunk activity.
"""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator

from benchpy.b30.watchdog import collect_with_idle_timeout

CHUNK_COUNT: int = 4
CHUNK_INTERVAL_SEC: float = 0.05
IDLE_TIMEOUT_SEC: float = 0.11


class TestCollectWithIdleTimeout(unittest.IsolatedAsyncioTestCase):
    async def test_collects_all_chunks_while_stream_is_active(self) -> None:
        async def stream() -> AsyncIterator[str]:
            import asyncio

            for index in range(CHUNK_COUNT):
                await asyncio.sleep(CHUNK_INTERVAL_SEC)
                yield f"chunk-{index}"

        chunks = await collect_with_idle_timeout(stream(), IDLE_TIMEOUT_SEC)
        self.assertEqual(chunks, [f"chunk-{index}" for index in range(CHUNK_COUNT)])

    async def test_empty_stream_returns_no_chunks(self) -> None:
        async def stream() -> AsyncIterator[str]:
            return
            yield "unused"

        chunks = await collect_with_idle_timeout(stream(), IDLE_TIMEOUT_SEC)
        self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main()
`
}
