"""Abstract engine interfaces and data contracts for every gateway job.

HTTP and WebSocket route modules depend only on the interfaces and dataclasses
defined here. Model libraries (llama.cpp clients, sherpa-onnx, ONNX Runtime,
Presidio, etc.) must live in separate engine modules and must never be imported
by route handlers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(slots=True)
class EngineHealth:
    """Result of a live health probe against an engine."""

    healthy: bool
    model: str | None = None
    detail: str | None = None
    error: str | None = None


class BaseEngine(ABC):
    """Lifecycle and health contract shared by every engine."""

    @property
    @abstractmethod
    def engine_label(self) -> str:
        """Human-readable label for /status (must be 'fake engine' for fake engines)."""

    @property
    def is_fake(self) -> bool:
        return False

    @abstractmethod
    async def warm(self, timeout_s: float) -> None:
        """Prepare the engine so requests can run without loading or downloading."""

    @abstractmethod
    async def health(self, timeout_s: float) -> EngineHealth:
        """Run a real, bounded health probe against the engine."""

    async def close(self) -> None:
        """Release resources held by the engine on gateway shutdown."""


# ------------------------------------------------------------------ Language model
@dataclass(slots=True)
class ModelInfo:
    id: str
    owned_by: str = "local"
    created: int = 0


class ChatEngine(BaseEngine):
    """Contract for an OpenAI-compatible chat completions backend."""

    @abstractmethod
    async def list_models(self, timeout_s: float) -> list[ModelInfo]:
        """Return models currently served by the backend."""

    @abstractmethod
    async def resolve_model(self, requested_model: str, timeout_s: float) -> str:
        """Resolve which backend model id will serve this request."""

    async def resolve_alias_target(self, target_model: str, timeout_s: float) -> str:
        """Resolve an explicit model-alias target, preferring it over a default model when supported."""
        return await self.resolve_model(target_model, timeout_s=timeout_s)

    @abstractmethod
    async def complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        """Run a non-streaming chat completion and return the parsed JSON object."""

    @abstractmethod
    def stream(self, payload: dict[str, Any], timeout_s: float) -> AsyncIterator[dict[str, Any]]:
        """Stream parsed SSE chunk objects from a streaming chat completion."""


# ------------------------------------------------------------------ Embeddings
@dataclass(slots=True)
class EmbeddingInfo:
    model: str
    dimensions: int
    supports_matryoshka: bool = False
    min_dimensions: int = 1
    max_input_tokens: int | None = None
    supports_input_type: bool = True


@dataclass(slots=True)
class EmbeddingResult:
    vectors: list[list[float]]
    model: str
    prompt_tokens: int | None = None
    total_tokens: int | None = None


class EmbeddingEngine(BaseEngine):
    """Contract for text embedding backends (e.g., llama-server --embedding, ONNX Runtime)."""

    @abstractmethod
    def info(self) -> EmbeddingInfo:
        """Describe the served model, native dimensions, and shortening support."""

    @abstractmethod
    async def embed(
        self,
        texts: list[str],
        *,
        input_type: Literal["query", "document"] | None = None,
        timeout_s: float,
    ) -> EmbeddingResult:
        """Compute native-dimension L2-normalised embeddings for ``texts``."""


# ------------------------------------------------------------------ Finished recordings (STT)
@dataclass(slots=True)
class WordTiming:
    word: str
    start_s: float
    end_s: float
    confidence: float | None = None
    speaker: str | None = None


@dataclass(slots=True)
class TranscriptSegment:
    id: int
    start_s: float
    end_s: float
    text: str
    speaker: str | None = None
    language: str | None = None
    confidence: float | None = None
    words: list[WordTiming] = field(default_factory=list)


@dataclass(slots=True)
class TranscriptionRequest:
    audio_path: str
    language: str | None = None
    candidate_languages: list[str] = field(default_factory=list)
    phrase_list: list[str] = field(default_factory=list)
    diarize: bool = False
    min_speakers: int | None = None
    max_speakers: int | None = None
    word_timestamps: bool = False


@dataclass(slots=True)
class TranscriptionChunk:
    chunk_index: int
    total_chunks: int | None
    audio_duration_s: float
    segments: list[TranscriptSegment]
    language: str | None = None
    model: str = ""


class TranscriptionEngine(BaseEngine):
    """Contract for offline speech-to-text with optional speaker separation.

    Engines yield results chunk by chunk so the caller can enforce deadlines,
    report progress, keep memory bounded, and cancel work cleanly between chunks.
    """

    @abstractmethod
    def transcribe_chunks(self, request: TranscriptionRequest) -> AsyncIterator[TranscriptionChunk]:
        """Yield ``TranscriptionChunk`` items in chronological order."""


# ------------------------------------------------------------------ Live speech (WebSocket)
@dataclass(slots=True)
class RealtimeSessionConfig:
    sample_rate: int = 16000
    channels: int = 1
    encoding: str = "pcm_s16le"
    candidate_languages: list[str] = field(default_factory=list)
    phrase_list: list[str] = field(default_factory=list)
    diarization: bool = True
    second_pass: bool = False


@dataclass(slots=True)
class RealtimeEvent:
    """Single event emitted by a live speech session."""

    type: Literal[
        "transcript.partial",
        "transcript.final",
        "transcript.revised",
        "speaker.updated",
        "session.error",
    ]
    payload: dict[str, Any]


class RealtimeSession(ABC):
    """Active streaming recognition session owned by one WebSocket connection."""

    @abstractmethod
    async def push_audio(self, pcm_bytes: bytes) -> None:
        """Feed headerless 16 kHz mono 16-bit signed little-endian PCM bytes."""

    async def skip_audio(self, skipped_bytes: int) -> None:
        """Advance the cumulative audio timeline when frames are dropped under back-pressure."""
        return None

    @abstractmethod
    async def update_config(
        self,
        *,
        candidate_languages: list[str] | None = None,
        phrase_list: list[str] | None = None,
    ) -> None:
        """Update candidate languages and/or custom word list mid-session."""

    @abstractmethod
    async def finish(self) -> None:
        """Signal end-of-audio and flush any pending utterance."""

    @abstractmethod
    async def close(self) -> None:
        """Abort immediately and release session resources (e.g., on disconnect)."""

    @abstractmethod
    def events(self) -> AsyncIterator[RealtimeEvent]:
        """Yield live transcription and speaker events until the session ends."""


class RealtimeTranscriptionEngine(BaseEngine):
    """Contract for live streaming speech-to-text (e.g., sherpa-onnx, NeMo-Speech.cpp)."""

    @abstractmethod
    async def open_session(self, config: RealtimeSessionConfig) -> RealtimeSession:
        """Create a new streaming session with the validated audio and language config."""


# ------------------------------------------------------------------ Personal data (PII)
@dataclass(slots=True)
class PIIEntity:
    """Detected span with Python string (Unicode code point) offsets and raw model score."""

    entity_type: str
    start: int
    end: int
    score: float


class PIIEngine(BaseEngine):
    """Contract for PII detectors (e.g., Presidio rules + ONNX token classifiers).

    Engines must return Python str (Unicode code point) start/end offsets relative
    to the given chunk text and raw, un-rescaled scores in [0.0, 1.0].
    """

    @abstractmethod
    def supported_entities(self) -> frozenset[str]:
        """Return the set of recognised Presidio-style entity category names."""

    @abstractmethod
    async def analyze_chunk(
        self,
        text: str,
        *,
        language: str,
        entities: list[str] | None = None,
        timeout_s: float,
    ) -> list[PIIEntity]:
        """Detect PII spans inside a single text chunk."""


# ------------------------------------------------------------------ Translation
@dataclass(slots=True)
class LanguageInfo:
    code: str
    name: str
    targets: list[str]


@dataclass(slots=True)
class DetectedLanguage:
    language: str
    confidence: float  # probability in [0.0, 1.0]


@dataclass(slots=True)
class TranslationRequest:
    """Explicit translation input isolating untrusted text from language metadata."""

    text: str
    source_language: str | None
    target_language: str
    format: Literal["text", "html"] = "text"


@dataclass(slots=True)
class TranslationOutput:
    text: str
    model: str


class TranslationEngine(BaseEngine):
    """Contract for translation and language detection backends.

    Implementations receive untrusted text via ``TranslationRequest.text`` and
    must isolate it from instructions. The HTTP layer additionally validates
    outputs against empty, copied, and runaway responses.
    """

    @abstractmethod
    def supported_languages(self) -> list[LanguageInfo]:
        """Return supported source/target language records."""

    @abstractmethod
    async def detect_language(self, text: str, *, timeout_s: float) -> list[DetectedLanguage]:
        """Return candidate detected languages sorted by descending confidence in [0.0, 1.0]."""

    @abstractmethod
    async def translate(self, request: TranslationRequest, *, timeout_s: float) -> TranslationOutput:
        """Translate ``request.text`` into ``request.target_language``."""


# ------------------------------------------------------------------ Image generation
@dataclass(slots=True)
class ImageGenerationRequest:
    prompt: str
    n: int = 1
    size: str = "1024x1024"
    response_format: Literal["b64_json"] = "b64_json"
    model: str | None = None


@dataclass(slots=True)
class ImageGenerationResult:
    created: int
    images_b64: list[str]
    model: str


class ImageEngine(BaseEngine):
    """Contract for optional image generation backends (workstation tier)."""

    @abstractmethod
    async def generate(self, request: ImageGenerationRequest, *, timeout_s: float) -> ImageGenerationResult:
        """Generate one or more PNG images encoded as base64."""
