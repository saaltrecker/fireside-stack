"""Deterministic fake engines for development and offline testing.

Every engine in this module sets ``is_fake = True`` and ``engine_label = "fake engine"``
so ``GET /status`` reports plainly that results come from a fake engine.
None of these engines import model libraries or access the network.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import struct
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

from gateway.engines.base import (
    ChatEngine,
    DetectedLanguage,
    EmbeddingEngine,
    EmbeddingInfo,
    EmbeddingResult,
    EngineHealth,
    ImageEngine,
    ImageGenerationRequest,
    ImageGenerationResult,
    LanguageInfo,
    ModelInfo,
    PIIEngine,
    PIIEntity,
    RealtimeEvent,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeTranscriptionEngine,
    TranscriptSegment,
    TranscriptionChunk,
    TranscriptionEngine,
    TranscriptionRequest,
    TranslationEngine,
    TranslationOutput,
    TranslationRequest,
    WordTiming,
)

# 1x1 transparent PNG (68 bytes), used only when FakeImageEngine is explicitly enabled.
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


# ------------------------------------------------------------------ Fake Chat
class FakeChatEngine(ChatEngine):
    """Deterministic fake chat engine for development without a running model server."""

    def __init__(self, *, model_name: str = "fake-chat-1", delay_s: float = 0.0) -> None:
        self._model_name = model_name
        self._delay_s = delay_s
        self.cancelled_count = 0

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model=self._model_name, detail="deterministic fake chat engine")

    async def list_models(self, timeout_s: float) -> list[ModelInfo]:
        return [ModelInfo(id=self._model_name, owned_by="fake-engine", created=1700000000)]

    async def resolve_model(self, requested_model: str, timeout_s: float) -> str:
        return self._model_name

    def _build_reply(self, payload: dict[str, Any]) -> str:
        messages = payload.get("messages") or []
        last_user = ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                last_user = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                break

        rf = payload.get("response_format")
        if isinstance(rf, dict) and rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema") or {}
            return json.dumps(_synthesize_from_schema(schema, last_user), ensure_ascii=False)

        return f"[fake] {last_user}".strip()

    async def complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        if self._delay_s > 0:
            try:
                await asyncio.sleep(self._delay_s)
            except asyncio.CancelledError:
                self.cancelled_count += 1
                raise

        reply = self._build_reply(payload)
        return {
            "id": "chatcmpl-fake-1",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self._model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
        }

    async def stream(self, payload: dict[str, Any], timeout_s: float) -> AsyncIterator[dict[str, Any]]:
        reply = self._build_reply(payload)
        words = reply.split(" ")
        created = int(time.time())
        try:
            for idx, word in enumerate(words):
                if self._delay_s > 0:
                    await asyncio.sleep(self._delay_s)
                piece = word if idx == 0 else f" {word}"
                yield {
                    "id": "chatcmpl-fake-stream-1",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self._model_name,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
            yield {
                "id": "chatcmpl-fake-stream-1",
                "object": "chat.completion.chunk",
                "created": created,
                "model": self._model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        except asyncio.CancelledError:
            self.cancelled_count += 1
            raise


def _synthesize_from_schema(schema: dict[str, Any], seed_text: str) -> Any:
    """Build a minimal valid instance for simple JSON schemas in fake dev mode."""
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    if kind == "object":
        props = schema.get("properties") or {}
        out: dict[str, Any] = {}
        for key, sub in props.items():
            if isinstance(sub, dict):
                out[key] = _synthesize_from_schema(sub, seed_text)
        return out
    if kind == "array":
        item_schema = schema.get("items") or {"type": "string"}
        return [_synthesize_from_schema(item_schema, seed_text)]
    if kind == "integer":
        return 1
    if kind == "number":
        return 1.0
    if kind == "boolean":
        return True
    return seed_text or "fake"


# ------------------------------------------------------------------ Fake Embeddings
class FakeEmbeddingEngine(EmbeddingEngine):
    """Deterministic hash-based fake embedding engine with configurable dimensions."""

    def __init__(
        self,
        *,
        model_name: str = "fake-embed-1",
        dimensions: int = 64,
        supports_matryoshka: bool = True,
        min_dimensions: int = 8,
        max_input_tokens: int = 8192,
        token_counter: Callable[[str], int] | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self._model_name = model_name
        self._dimensions = dimensions
        self._supports_matryoshka = supports_matryoshka
        self._min_dimensions = min_dimensions
        self._max_input_tokens = max_input_tokens
        self._token_counter = token_counter
        self._delay_s = delay_s
        self.cancelled_count = 0
        self.last_calls: list[tuple[list[str], str | None]] = []

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model=self._model_name, detail=f"deterministic fake ({self._dimensions}d)")

    def info(self) -> EmbeddingInfo:
        return EmbeddingInfo(
            model=self._model_name,
            dimensions=self._dimensions,
            supports_matryoshka=self._supports_matryoshka,
            min_dimensions=self._min_dimensions,
            max_input_tokens=self._max_input_tokens,
            supports_input_type=True,
        )

    def _vector_for(self, text: str, input_type: str | None) -> list[float]:
        tagged = f"{input_type}:{text}" if input_type else text
        raw: list[float] = []
        counter = 0
        while len(raw) < self._dimensions:
            digest = hashlib.sha256(f"{counter}:{tagged}".encode("utf-8")).digest()
            for offset in range(0, len(digest), 4):
                if len(raw) >= self._dimensions:
                    break
                (val_u32,) = struct.unpack("<I", digest[offset : offset + 4])
                # Map uint32 deterministically to [-1.0, 1.0].
                raw.append((val_u32 / 2147483647.5) - 1.0)
            counter += 1
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    async def embed(
        self,
        texts: list[str],
        *,
        input_type: Literal["query", "document"] | None = None,
        timeout_s: float,
    ) -> EmbeddingResult:
        if self._delay_s > 0:
            try:
                await asyncio.sleep(self._delay_s)
            except asyncio.CancelledError:
                self.cancelled_count += 1
                raise

        self.last_calls.append((list(texts), input_type))
        vectors = [self._vector_for(t, input_type) for t in texts]
        prompt_tokens: int | None = None
        total_tokens: int | None = None
        if self._token_counter is not None:
            total = sum(self._token_counter(t) for t in texts)
            prompt_tokens = total
            total_tokens = total
        return EmbeddingResult(
            vectors=vectors,
            model=self._model_name,
            prompt_tokens=prompt_tokens,
            total_tokens=total_tokens,
        )


# ------------------------------------------------------------------ Fake Transcription (offline/batch)
class FakeTranscriptionEngine(TranscriptionEngine):
    """Deterministic chunked fake transcription engine for sync and job endpoints."""

    def __init__(
        self,
        *,
        model_name: str = "fake-stt-1",
        num_chunks: int = 2,
        chunk_delay_s: float = 0.0,
    ) -> None:
        self._model_name = model_name
        self._num_chunks = max(1, num_chunks)
        self._chunk_delay_s = chunk_delay_s
        self.chunks_started = 0
        self.chunks_completed = 0
        self.cancelled_count = 0
        self.last_request: TranscriptionRequest | None = None

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model=self._model_name, detail="deterministic fake transcription engine")

    async def transcribe_chunks(self, request: TranscriptionRequest) -> AsyncIterator[TranscriptionChunk]:
        self.last_request = request
        size_bytes = os.path.getsize(request.audio_path) if os.path.exists(request.audio_path) else 0
        # Derive a deterministic duration (16 kHz mono 16-bit = 32000 B/s, floor 2.0 s).
        total_duration_s = max(2.0, round(size_bytes / 32000.0, 2))
        chunk_dur = round(total_duration_s / self._num_chunks, 2)

        chosen_lang = request.language or (request.candidate_languages[0] if request.candidate_languages else "de")
        phrase_hint = request.phrase_list[0] if request.phrase_list else None

        try:
            for idx in range(self._num_chunks):
                self.chunks_started += 1
                if self._chunk_delay_s > 0:
                    await asyncio.sleep(self._chunk_delay_s)

                start_s = round(idx * chunk_dur, 2)
                end_s = round((idx + 1) * chunk_dur, 2)
                speaker = f"speaker_{(idx % 2) + 1}" if request.diarize else None
                if idx == 0 and phrase_hint:
                    tokens = ["Fake", "transcript", "about", phrase_hint]
                else:
                    tokens = ["Fake", "transcript", f"chunk-{idx + 1}"]

                word_step = round((end_s - start_s) / max(len(tokens), 1), 3)
                words = [
                    WordTiming(
                        word=tok,
                        start_s=round(start_s + w_idx * word_step, 3),
                        end_s=round(min(end_s, start_s + (w_idx + 1) * word_step), 3),
                        confidence=0.92,
                        speaker=speaker,
                    )
                    for w_idx, tok in enumerate(tokens)
                ]
                segment = TranscriptSegment(
                    id=idx,
                    start_s=start_s,
                    end_s=end_s,
                    text=" ".join(tokens),
                    speaker=speaker,
                    language=chosen_lang,
                    confidence=0.92,
                    words=words if request.word_timestamps else [],
                )
                self.chunks_completed += 1
                yield TranscriptionChunk(
                    chunk_index=idx,
                    total_chunks=self._num_chunks,
                    audio_duration_s=total_duration_s,
                    segments=[segment],
                    language=chosen_lang,
                    model=self._model_name,
                )
        except asyncio.CancelledError:
            self.cancelled_count += 1
            raise


# ------------------------------------------------------------------ Fake Realtime Speech
class _FakeRealtimeSession(RealtimeSession):
    """Deterministic live speech session emitting partial, final, revised, and speaker updates."""

    def __init__(
        self,
        config: RealtimeSessionConfig,
        *,
        utterance_bytes: int,
        frame_delay_s: float,
    ) -> None:
        self._config = RealtimeSessionConfig(
            sample_rate=config.sample_rate,
            channels=config.channels,
            encoding=config.encoding,
            candidate_languages=list(config.candidate_languages),
            phrase_list=list(config.phrase_list),
            diarization=config.diarization,
            second_pass=config.second_pass,
        )
        self._utterance_bytes = max(320, utterance_bytes)
        self._frame_delay_s = frame_delay_s
        self._events: asyncio.Queue[RealtimeEvent | None] = asyncio.Queue()
        self._closed = False
        self._finished = False
        self._total_bytes = 0
        self._utt_start_bytes = 0
        self._utt_bytes = 0
        self._utt_seq = 1
        self._frames_in_utt = 0

    def _active_language(self) -> str:
        return self._config.candidate_languages[0] if self._config.candidate_languages else "de-DE"

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self._closed:
            self._events.put_nowait(RealtimeEvent(type=event_type, payload=payload))  # type: ignore[arg-type]

    def _emit_final_sequence(self) -> None:
        if self._utt_bytes <= 0:
            return
        utt_id = f"utt_{self._utt_seq}"
        start_ms = self._utt_start_bytes // 32
        duration_ms = max(1, (self._total_bytes - self._utt_start_bytes) // 32)
        lang = self._active_language()
        term = self._config.phrase_list[0] if self._config.phrase_list else None
        live_words = ["Live", f"utterance-{self._utt_seq}"]
        if term:
            live_words.append(term)
        live_text = " ".join(live_words)

        step_ms = max(1, duration_ms // len(live_words))
        word_timings = [
            {
                "word": w,
                "start_ms": start_ms + idx * step_ms,
                "end_ms": min(start_ms + duration_ms, start_ms + (idx + 1) * step_ms),
                "confidence": 0.91,
            }
            for idx, w in enumerate(live_words)
        ]

        provisional_label = f"provisional_{((self._utt_seq - 1) % 2) + 1}" if self._config.diarization else None
        stable_label = f"speaker_{((self._utt_seq - 1) % 2) + 1}" if self._config.diarization else None

        self._emit(
            "transcript.final",
            {
                "utterance_id": utt_id,
                "text": live_text,
                "start_ms": start_ms,
                "duration_ms": duration_ms,
                "language": lang,
                "confidence": 0.91,
                "speaker": provisional_label,
                "speaker_provisional": bool(self._config.diarization),
                "words": word_timings,
            },
        )

        if self._config.second_pass:
            revised_text = f"{live_text}."
            revised_words = [
                {
                    "word": (f"{w}." if idx == len(live_words) - 1 else w),
                    "start_ms": start_ms + idx * step_ms,
                    "end_ms": min(start_ms + duration_ms, start_ms + (idx + 1) * step_ms),
                    "confidence": 0.96,
                }
                for idx, w in enumerate(live_words)
            ]
            self._emit(
                "transcript.revised",
                {
                    "utterance_id": utt_id,
                    "text": revised_text,
                    "language": lang,
                    "confidence": 0.96,
                    "words": revised_words,
                },
            )

        if self._config.diarization and stable_label is not None and provisional_label is not None:
            self._emit(
                "speaker.updated",
                {
                    "action": "stabilized",
                    "speaker": stable_label,
                    "previous_speaker": provisional_label,
                    "utterance_ids": [utt_id],
                },
            )

        self._utt_seq += 1
        self._utt_start_bytes = self._total_bytes
        self._utt_bytes = 0
        self._frames_in_utt = 0

    async def skip_audio(self, skipped_bytes: int) -> None:
        if self._closed or self._finished or skipped_bytes <= 0:
            return
        self._total_bytes += skipped_bytes
        if self._utt_bytes == 0:
            self._utt_start_bytes = self._total_bytes

    async def push_audio(self, pcm_bytes: bytes) -> None:
        if self._closed or self._finished or not pcm_bytes:
            return
        if self._frame_delay_s > 0:
            await asyncio.sleep(self._frame_delay_s)

        self._total_bytes += len(pcm_bytes)
        self._utt_bytes += len(pcm_bytes)
        self._frames_in_utt += 1

        utt_id = f"utt_{self._utt_seq}"
        start_ms = self._utt_start_bytes // 32
        duration_ms = max(1, (self._total_bytes - self._utt_start_bytes) // 32)
        lang = self._active_language()
        # With diarization on: first partial has speaker "unknown", subsequent partials have a provisional label.
        # With diarization off: speaker is None and speaker_provisional is False (matching transcript.final).
        if not self._config.diarization:
            speaker: str | None = None
            speaker_provisional = False
        elif self._frames_in_utt == 1:
            speaker = "unknown"
            speaker_provisional = True
        else:
            speaker = f"provisional_{((self._utt_seq - 1) % 2) + 1}"
            speaker_provisional = True
        self._emit(
            "transcript.partial",
            {
                "utterance_id": utt_id,
                "text": f"Live partial {self._utt_seq}.{self._frames_in_utt}",
                "start_ms": start_ms,
                "duration_ms": duration_ms,
                "speaker": speaker,
                "speaker_provisional": speaker_provisional,
                "language": lang,
            },
        )

        if self._utt_bytes >= self._utterance_bytes:
            self._emit_final_sequence()

    async def update_config(
        self,
        *,
        candidate_languages: list[str] | None = None,
        phrase_list: list[str] | None = None,
    ) -> None:
        if candidate_languages is not None:
            self._config.candidate_languages = list(candidate_languages)
        if phrase_list is not None:
            self._config.phrase_list = list(phrase_list)

    async def finish(self) -> None:
        if self._finished or self._closed:
            return
        self._finished = True
        self._emit_final_sequence()
        self._events.put_nowait(None)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._events.put_nowait(None)

    async def events(self) -> AsyncIterator[RealtimeEvent]:
        while True:
            evt = await self._events.get()
            if evt is None:
                break
            yield evt


class FakeRealtimeTranscriptionEngine(RealtimeTranscriptionEngine):
    """Factory for deterministic fake live speech sessions."""

    def __init__(
        self,
        *,
        model_name: str = "fake-realtime-stt-1",
        utterance_bytes: int = 16000,
        frame_delay_s: float = 0.0,
    ) -> None:
        self._model_name = model_name
        self._utterance_bytes = utterance_bytes
        self._frame_delay_s = frame_delay_s
        self.sessions_opened = 0

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model=self._model_name, detail="deterministic fake live speech engine")

    async def open_session(self, config: RealtimeSessionConfig) -> RealtimeSession:
        self.sessions_opened += 1
        return _FakeRealtimeSession(
            config,
            utterance_bytes=self._utterance_bytes,
            frame_delay_s=self._frame_delay_s,
        )


# ------------------------------------------------------------------ Fake PII
FAKE_PII_ENTITIES: frozenset[str] = frozenset(
    {
        "EMAIL_ADDRESS",
        "IBAN_CODE",
        "PHONE_NUMBER",
        "URL",
        "IP_ADDRESS",
        "PERSON",
        "ORGANIZATION",
        "LOCATION",
    }
)

_FAKE_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("EMAIL_ADDRESS", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), 0.99),
    ("IBAN_CODE", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?\d{4}){3,5}(?:\s?\d{1,4})?\b"), 0.97),
    ("PHONE_NUMBER", re.compile(r"(?<!\w)\+\d{1,3}(?:[\s-]\d{2,8}){2,4}\b"), 0.95),
    ("URL", re.compile(r"https?://[^\s,;]+"), 0.96),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), 0.94),
    (
        "PERSON",
        re.compile(r"\b(?:Anna\s+Schmidt|Max\s+Mustermann|Dr\.\s+Weber|Jürgen\s+Müller|Müller)\b"),
        0.87,
    ),
    ("ORGANIZATION", re.compile(r"\b(?:Acme\s+GmbH|Stadtwerke\s+Nord)\b"), 0.84),
    ("LOCATION", re.compile(r"\b(?:München|Berlin|Hamburg)\b"), 0.82),
)


class FakePIIEngine(PIIEngine):
    """Deterministic rule-based fake PII engine returning exact Python code-point offsets."""

    def __init__(self, *, model_name: str = "fake-pii-1", delay_s: float = 0.0) -> None:
        self._model_name = model_name
        self._delay_s = delay_s
        self.calls: int = 0
        self.cancelled_count: int = 0

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model=self._model_name, detail="deterministic fake PII engine")

    def supported_entities(self) -> frozenset[str]:
        return FAKE_PII_ENTITIES

    async def analyze_chunk(
        self,
        text: str,
        *,
        language: str,
        entities: list[str] | None = None,
        timeout_s: float,
    ) -> list[PIIEntity]:
        if self._delay_s > 0:
            try:
                await asyncio.sleep(self._delay_s)
            except asyncio.CancelledError:
                self.cancelled_count += 1
                raise

        self.calls += 1
        allowed = set(entities) if entities is not None else FAKE_PII_ENTITIES
        found: list[PIIEntity] = []
        for entity_type, pattern, score in _FAKE_PII_PATTERNS:
            if entity_type not in allowed:
                continue
            for match in pattern.finditer(text):
                found.append(
                    PIIEntity(
                        entity_type=entity_type,
                        start=match.start(),
                        end=match.end(),
                        score=score,
                    )
                )
        return found


# ------------------------------------------------------------------ Fake Translation
_FAKE_LANGS: tuple[tuple[str, str], ...] = (
    ("de", "German"),
    ("en", "English"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
)

_DE_HINTS = re.compile(r"\b(der|die|das|und|ist|nicht|ich|wir|guten|danke|bitte|über|für)\b|[äöüß]", re.IGNORECASE)
_FR_HINTS = re.compile(r"\b(le|la|les|bonjour|merci|avec|pour|nous|est)\b|[éèêçà]", re.IGNORECASE)
_ES_HINTS = re.compile(r"\b(el|la|los|hola|gracias|para|con|nosotros|está)\b|[ñáíóú¿¡]", re.IGNORECASE)


class FakeTranslationEngine(TranslationEngine):
    """Deterministic fake translation engine with optional override hooks for testing guards."""

    def __init__(
        self,
        *,
        model_name: str = "fake-translate-1",
        delay_s: float = 0.0,
        override_fn: Callable[[TranslationRequest], str] | None = None,
    ) -> None:
        self._model_name = model_name
        self._delay_s = delay_s
        self._override_fn = override_fn
        self.translate_calls: list[TranslationRequest] = []
        self.detect_calls: list[str] = []
        self.cancelled_count: int = 0

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model=self._model_name, detail="deterministic fake translation engine")

    def supported_languages(self) -> list[LanguageInfo]:
        codes = [code for code, _ in _FAKE_LANGS]
        return [
            LanguageInfo(code=code, name=name, targets=[t for t in codes if t != code])
            for code, name in _FAKE_LANGS
        ]

    async def detect_language(self, text: str, *, timeout_s: float) -> list[DetectedLanguage]:
        if self._delay_s > 0:
            try:
                await asyncio.sleep(self._delay_s)
            except asyncio.CancelledError:
                self.cancelled_count += 1
                raise

        self.detect_calls.append(text)
        if not any(ch.isalpha() for ch in text):
            return [DetectedLanguage(language="und", confidence=0.0)]
        de_hits = len(_DE_HINTS.findall(text))
        fr_hits = len(_FR_HINTS.findall(text))
        es_hits = len(_ES_HINTS.findall(text))
        if de_hits >= max(fr_hits, es_hits) and de_hits > 0:
            return [DetectedLanguage(language="de", confidence=0.95)]
        if fr_hits >= max(de_hits, es_hits) and fr_hits > 0:
            return [DetectedLanguage(language="fr", confidence=0.93)]
        if es_hits > 0:
            return [DetectedLanguage(language="es", confidence=0.93)]
        return [DetectedLanguage(language="en", confidence=0.92)]

    async def translate(self, request: TranslationRequest, *, timeout_s: float) -> TranslationOutput:
        if self._delay_s > 0:
            try:
                await asyncio.sleep(self._delay_s)
            except asyncio.CancelledError:
                self.cancelled_count += 1
                raise

        self.translate_calls.append(request)
        if self._override_fn is not None:
            return TranslationOutput(text=self._override_fn(request), model=self._model_name)

        src = request.source_language or "auto"
        return TranslationOutput(
            text=f"[{src}->{request.target_language}] {request.text}",
            model=self._model_name,
        )


# ------------------------------------------------------------------ Fake Images
class FakeImageEngine(ImageEngine):
    """Deterministic fake image generator returning a valid 1x1 PNG (opt-in only)."""

    def __init__(self, *, model_name: str = "fake-image-1") -> None:
        self._model_name = model_name

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model=self._model_name, detail="deterministic fake image engine")

    async def generate(self, request: ImageGenerationRequest, *, timeout_s: float) -> ImageGenerationResult:
        # Validate base64 constant is decodable PNG bytes.
        _ = base64.b64decode(_TINY_PNG_B64)
        return ImageGenerationResult(
            created=int(time.time()),
            images_b64=[_TINY_PNG_B64 for _ in range(request.n)],
            model=self._model_name,
        )
