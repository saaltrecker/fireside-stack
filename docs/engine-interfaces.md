# Engine Interfaces

Every gateway job talks exclusively to an abstract base class defined in [gateway/engines/base.py](../gateway/engines/base.py). HTTP and WebSocket routes never import model runtimes (`llama-server` helpers beyond generic HTTP, `sherpa-onnx`, `onnxruntime`, `presidio-analyzer`, `lingua`, `torch`, etc.). Real engine implementations belong in separate modules under `gateway/engines/` and are wired in `EngineRegistry.from_settings`.

## Common contract (`BaseEngine`)

Every engine inherits from `BaseEngine` and implements:

- `engine_label -> str`: Plain human-readable identifier shown by `GET /status` and written to the call log. Fake engines must return `"fake engine"`. Real engines should name the runtime (for example `"llama-server"`, `"sherpa-onnx"`, `"nemo-speech.cpp"`, `"presidio+onnx"`).
- `is_fake -> bool`: `False` for real engines, `True` for fake engines.
- `async def warm(timeout_s: float) -> None`: Loads local weights from disk, allocates sessions, or checks connectivity to a local model server. Must never download files from the internet at request time and must raise on failure so the job stays `warmed=False` (HTTP `503` with `Retry-After`).
- `async def health(timeout_s: float) -> EngineHealth`: Executes a real, bounded health probe (e.g., `GET /models` or an in-process readiness check on loaded sessions) and returns `EngineHealth(healthy, model, detail, error)`. Must never report `healthy=True` without checking that the engine can actually serve requests.
- `async def close() -> None`: Releases sockets, file handles, and worker threads on gateway shutdown.

All async engine methods must honour `asyncio.CancelledError` promptly so per-request deadlines and client disconnects actually stop work instead of leaking compute in the background. When wrapping blocking CPU libraries with `asyncio.to_thread(...)`, chunk work or check a cancellation flag between steps.

---

## 1. `ChatEngine` (Language model)

Target runtimes: `llama.cpp` `llama-server`, LM Studio, vLLM (via OpenAI-compatible HTTP). Already implemented in [gateway/engines/chat_upstream.py](../gateway/engines/chat_upstream.py).

Methods:
- `async def list_models(timeout_s: float) -> list[ModelInfo]`
- `async def resolve_model(requested_model: str, timeout_s: float) -> str`
- `async def complete(payload: dict[str, Any], timeout_s: float) -> dict[str, Any]`
- `def stream(payload: dict[str, Any], timeout_s: float) -> AsyncIterator[dict[str, Any]]`

Notes for real runtimes:
- `warm()` checks `GET /models` and runs a 1-token `/chat/completions` probe against the resolved model so the model is loaded and serving before `warmed=True` (for LM Studio, also disable idle auto-unload). `health()` probes `GET /models` without running inference.
- `stream()` must close the upstream HTTP stream inside a `finally:` block whenever the caller disconnects, cancels, or hits the deadline.
- `complete()` and `stream()` should return raw upstream choices; reasoning tag stripping, empty-answer rejection, JSON-schema retry-once, and tool-call retry-once are handled uniformly by `gateway/routes/chat.py`.

---

## 2. `EmbeddingEngine`

Target runtimes: `llama-server --embedding --pooling last` (e.g. `Qwen3-Embedding-4B`) or `onnxruntime` (e.g. `multilingual-e5-large-instruct`).

Methods:
- `def info() -> EmbeddingInfo`: Declares `model`, native `dimensions`, `supports_matryoshka`, `min_dimensions`, `max_input_tokens`, and `supports_input_type`.
- `async def embed(texts: list[str], *, input_type: Literal["query", "document"] | None, timeout_s: float) -> EmbeddingResult`

Contract rules:
- Return L2-normalised vectors of exact native length `info().dimensions`. Dimension shortening and L2 re-normalisation (when `supports_matryoshka=True`) and float32/base64 encoding are done in `gateway/routes/embeddings.py`.
- Apply any model-specific prefix or instruction (such as `"query: "` vs `"passage: "` or Qwen3 task instructions) inside `embed()` based on `input_type`.
- Populate `prompt_tokens` and `total_tokens` **only** from the real tokenizer or server response. Return `None` if unavailable; never estimate from whitespace.
- Serialize access to non-thread-safe tokenizers inside the engine so concurrent HTTP calls cannot fail with tokenizer borrow errors.

---

## 3. `TranscriptionEngine` (Finished recordings)

Target runtimes: `sherpa-onnx` offline ASR (`Parakeet TDT 0.6B v3` / `Parakeet Ultra` with `whisper.cpp` forced-language fallback) paired with offline diarisation (`pyannote` community-1 or `Nemotron-3-Diarization`).

Method:
- `def transcribe_chunks(request: TranscriptionRequest) -> AsyncIterator[TranscriptionChunk]`

Inputs in `TranscriptionRequest`:
- `audio_path`: local path to uploaded audio (temporary file owned by the gateway; deleted after `transcribe_chunks` returns or is closed).
- `language`: optional pinned language code.
- `candidate_languages`: optional list of up to 10 candidate locales/codes.
- `phrase_list`: optional list of up to 500 domain terms for biasing/hotwords.
- `diarize`, `min_speakers`, `max_speakers`: speaker separation settings.
- `word_timestamps`: whether per-word timings are requested.

Contract rules:
- Decode and process long recordings in bounded windows/chunks rather than loading full multi-hour feature arrays into memory at once.
- Yield one `TranscriptionChunk` per processed window so the job manager can update progress, check the job deadline, and stop work immediately between chunks on `DELETE /v1/audio/transcription-jobs/{id}`.
- Return consistent speaker labels (e.g., `speaker_1`, `speaker_2`) and accurate per-word timestamps across chunks.
- Handle language mapping explicitly (for example mapping `nb-NO` to the backend's Norwegian code) rather than dropping candidates silently.

---

## 4. `RealtimeTranscriptionEngine` and `RealtimeSession` (Live speech)

Target runtimes:
- `sherpa-onnx` streaming (`Nemotron 3.5 ASR Streaming 0.6B`) + per-utterance language identification (`Whisper` candidate-restricted ID) + offline second pass (`Parakeet` / `Whisper`) + online speaker labelling, or
- `NeMo-Speech.cpp` server (`Nemotron 3.5 ASR Streaming` + `Nemotron-3-Diarization`).

Methods:
- `RealtimeTranscriptionEngine.open_session(config: RealtimeSessionConfig) -> RealtimeSession`
- `RealtimeSession.push_audio(pcm_bytes: bytes) -> None` (headerless 16 kHz mono 16-bit signed little-endian PCM)
- `RealtimeSession.skip_audio(skipped_bytes: int) -> None` (advances cumulative timeline when frames are dropped under `drop_oldest` back-pressure)
- `RealtimeSession.update_config(candidate_languages, phrase_list) -> None` (mid-session update without breaking the cumulative audio-byte timeline)
- `RealtimeSession.finish() -> None` (flushes the pending utterance, optional second pass, and ends `events()`)
- `RealtimeSession.close() -> None` (aborts immediately on client disconnect and releases resources)
- `RealtimeSession.events() -> AsyncIterator[RealtimeEvent]`

Contract rules:
- All `start_ms` and `duration_ms` values must lie on the cumulative pushed-audio timeline (`32 bytes = 1 ms` at 16 kHz mono 16-bit PCM, including bytes accounted via `skip_audio`), even across internal recogniser restarts after `update_config`.
- Emit `transcript.partial` with `"speaker": "unknown"` until a provisional label exists when `diarization=True` (and `speaker=None, speaker_provisional=False` when `diarization=False`).
- Emit `transcript.final` with a unique `utterance_id`, `start_ms`, `duration_ms`, detected `language`, `confidence` (`None` if unknown — never invented), `speaker`, and `words` when available.
- When `config.second_pass=True`, emit `transcript.revised` reusing the exact same `utterance_id`.
- When a provisional speaker label stabilises or two labels merge, emit `speaker.updated` referencing the affected `utterance_ids`.

---

## 5. `PIIEngine` (Personal data)

Target runtimes: Presidio rule recognisers (check-digit patterns for IBAN, tax/social-security IDs, phone, email) combined with multilingual ONNX Runtime token classifiers and optional span extractors (`GLiNER2-PII`).

Methods:
- `def supported_entities() -> frozenset[str]`: Exact Presidio-style category names this engine can produce. The HTTP layer rejects any unknown category in `entities` with HTTP `400`.
- `async def analyze_chunk(text: str, *, language: str, entities: list[str] | None, timeout_s: float) -> list[PIIEntity]`

Contract rules:
- `start` and `end` must be Python `str` indices (Unicode code points) relative to the chunk `text`. UTF-16 conversion and long-text overlapping chunking + boundary merging (preserving boundary entities up to `FS_PII_CHUNK_OVERLAP_CHARS` in length) are handled by `gateway/routes/pii.py`.
- Return raw model/rule scores in `[0.0, 1.0]`. Never rescale or clamp scores to artificially clear a client threshold.
- Ensure `text` tokenisation stays within the underlying encoder's maximum token window (the gateway's `FS_PII_CHUNK_CHARS` can be tuned to match the model's window, or the engine can sub-window internally with overlap).

---

## 6. `TranslationEngine`

Target runtimes: `llama-server` running a dedicated translation model (such as `tencent/Hy-MT2-1.8B` / `Hy-MT2-7B` or `WPS-Qingqiu/Qingqiu-MT-9B`) paired with an offline language detector (`lingua`).

Methods:
- `def supported_languages() -> list[LanguageInfo]`
- `async def detect_language(text: str, *, timeout_s: float) -> list[DetectedLanguage]` (`confidence` in `[0.0, 1.0]`)
- `async def translate(request: TranslationRequest, *, timeout_s: float) -> TranslationOutput`

Contract rules:
- `TranslationRequest` separates untrusted `text` from `source_language`, `target_language`, and `format`. Implementations must apply the model's translation template or explicit delimiters so instruction-like text cannot be confused with system instructions, and must strip any reasoning tags before returning `TranslationOutput.text`.
- The HTTP layer above the engine skips texts without visible alphabetic characters (stripping HTML tags for `format="html"`), rejects empty outputs, unchanged long prose in another language, and runaway UTF-8-weighted expansion with HTTP `502` carrying both `failed_items` and per-item `translatedText` (`null` at failed positions).

---

## 7. `ImageEngine`

Target runtimes: `stable-diffusion.cpp` or workstation `diffusers` (`Z-Image-Turbo`, `FLUX.2 klein 4B`).

Method:
- `async def generate(request: ImageGenerationRequest, *, timeout_s: float) -> ImageGenerationResult`

Contract rules:
- Optional workstation-tier backend. When unconfigured (default), `POST /v1/images/generations` answers HTTP `501` without invoking any engine.
