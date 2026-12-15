# Fireside Stack

Fireside lets a community run AI for its participation platform on a computer or server it controls. It offers familiar AI interfaces to existing apps. A community can start on a laptop and use a more powerful machine when it needs one.

> Set up Fireside for our participation site and check that it works.

[Start with your assistant](docs/assistant-install.md) or open the desktop preview for your computer. An assistant with access to the host can use the [installation skill](skills/fireside-setup/SKILL.md) to identify the connection, install the local model and check the result. The operator should not have to identify their operating system, model format or server layout.

**Prototype status.** We tested [three browser workflows](docs/browser-checks.md) on fictional data. CONSUL displayed the Spanish proposal. Pol.is lost a topic in a combined label and deliberAIde misstated a vote. Keep generated text in human review. Full deployments and native Mac tests are pending. A separate client completed setup, six topic checks, authenticated local inference, restart and undo on Windows ARM64 and Ubuntu ARM64 under WSL. See the [test evidence](docs/evidence.md).

## For developers

### Try a five-person discussion

The town proposes turning a station car park into a garden. Three residents support it. One needs an accessible drop-off. A night-shift worker objects because there is no bus home. The five synthetic turns are in German, Spanish, English, Arabic and Turkish.

From the repository root, use Python 3.11 in a fresh virtual environment. The first run uses a scripted model response in memory. It needs no model weights, API key, account or running server.

```sh
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m examples.table
python -m pytest -q
```

Look for five source IDs and an empty `errors` list. Run the following negative control to remove the objection deliberately. The gateway still receives valid JSON, but the example reports `missing S5 (oppose)` and exits with code 1.

```sh
python -m examples.table --drop-objection
```

### Try your own model

Start a local OpenAI-compatible server with a loaded model and structured JSON output. Replace the model ID and port below with its settings. The demo contacts only the loopback address `127.0.0.1`. Use a server configured for local inference.

```sh
python -m examples.table --model YOUR_MODEL_ID --port 8080
```

The model assigns a stance to each source ID. The program copies the original text directly from the [five turns](examples/table.py) and checks each label against a reference kept out of the prompt. A missing, duplicated or misclassified turn fails the check. A server error exits with code 2. There is no fallback to scripted answers.

The scripted run tests the gateway and the checks. The local run evaluates one small case. See the [evidence and limits](docs/evidence.md) before interpreting either result.

## Architecture

The HTTP and WebSocket interface layer is decoupled from model runtimes through engine contracts ([docs/engine-interfaces.md](docs/engine-interfaces.md)). Route modules do not import machine-learning libraries.

## Current implementation status

The core gateway runs independently of the assistant and installer. Its routes are tested offline. The starter installer enables chat and compatible text routes. Other engines require separate configuration.

### Implemented now

- **Interface layer:** All HTTP and WebSocket interfaces listed below (including minimal Anthropic Messages and Ollama chat compatibility endpoints for existing civic platforms), configurable model-name aliasing (`FS_LLM_MODEL_ALIASES`), request validation (rejecting unknown fields on strict routes), bounded JSON and streaming multipart upload limits, per-request deadlines, client-disconnect cancellation propagation, structured metadata-only call logging (recording `requested_model` and `aliased` when a model alias is rewritten), optional bearer-token / `x-api-key` authentication, startup warm-up with background retry, on-demand warm-up (`POST /admin/warm`), and live health probing (`GET /status`).
- **Real HTTP forwarding engine (chat only):** `OpenAICompatibleChatEngine` (`FS_CHAT_ENGINE=upstream`) forwards `POST /v1/chat/completions`, `GET /v1/models`, and translated `POST /v1/responses`, `POST /v1/messages`, `POST /api/chat`, and `GET /api/tags` calls to a local OpenAI-compatible server (`llama-server` or LM Studio), with `trust_env=False` so environment or system proxies never receive prompts.
- **Deterministic fake engines (development and tests):** Selectable per job (`FS_*_ENGINE=fake` or `FS_ENGINES=fake` for the six core jobs). Fake engines are never the default: every job defaults to `none` (`not configured`), and `GET /status` reports `"fake engine"` plainly whenever a fake engine is active.

### Optional local adapters in the source build

These experimental CPU engines need additional Python packages and operator-provided model files. They are disabled by default. Models load from disk during warm-up.

- Embeddings use <code>FS_EMBEDDINGS_ENGINE=local</code> and <code>FS_EMBED_MODEL_DIR</code> with sentence-transformers, torch and local safetensors weights.
- Recorded speech uses <code>FS_TRANSCRIPTION_ENGINE=whisper</code> and <code>FS_WHISPER_DIR</code> with faster-whisper and NumPy. Use 16-bit mono or stereo PCM WAV, 8 to 48 kHz, at most one hour. Optional sherpa-onnx clustering uses both <code>FS_SPEAKER_SEGMENTATION</code> and <code>FS_SPEAKER_EMBEDDING</code> files. Speaker counts are automatic by default. For an exact count, enable diarization and set <code>min_speakers</code> and <code>max_speakers</code> to the same positive integer. The engine returns an error if clustering cannot produce that many speakers. Transcription supports a single language hint.
- Personal data detection uses <code>FS_PII_ENGINE=gliner</code> and <code>FS_GLINER_DIR</code> with GLiNER and torch. Validate it for your context. Do not rely on it as the sole privacy control.

### Test engines only

- Live speech transcription and live speaker separation (`sherpa-onnx` streaming + offline second pass / `NeMo-Speech.cpp`)
- Dedicated translation and offline language detection (`llama-server` translation models + `lingua`)
- Image generation (workstation tier; unconfigured by default and answers HTTP 501)

### Not built

- Benchmarks or accuracy measurements on real audio or transcripts
- Multi-process job store (in-memory worker queue assumes a single gateway process)
- Text sentiment analysis, key-phrase extraction, entity linking, or web-search grounding

## Network, warm-up, and security guarantees

- **No downloads or model loading inside requests:** Engines start and warm up during gateway startup (when `FS_WARM_ON_STARTUP=true`) or via an explicit `POST /admin/warm`. If a configured engine fails initial startup warm-up while `FS_WARM_ON_STARTUP=true`, the gateway retries warm-up automatically in the background every `FS_RETRY_AFTER_S` seconds and answers HTTP `503` with `Retry-After` until warm-up succeeds. For `FS_CHAT_ENGINE=upstream`, `warm()` checks `GET /models` and sends a 1-token `/chat/completions` probe against `FS_LLM_MODEL` (or the first non-embedding model from `/models` when unset) so that model is loaded and serving before traffic is accepted. If an upstream server lists unloaded models at `/models` (for example LM Studio with just-in-time loading), set `FS_LLM_MODEL` to the single model to serve and disable just-in-time loading and idle model auto-unload so request-time calls do not load or evict models. `GET /status` probes `GET /models` without running inference.
- **No outbound internet requests at request time:** Transcription endpoints accept multipart uploads only (no URL fetching). JSON Schema validation uses an empty offline `referencing.Registry()` and rejects external `$ref`/`$dynamicRef`/`$recursiveRef` URIs and unresolvable local references with HTTP `400`. `tiktoken` token-ID encodings are loaded offline during warm-up and block HTTP downloads. FastAPI's built-in `/docs`, `/redoc`, and `/openapi.json` endpoints (which load assets from public CDNs) are disabled. `OpenAICompatibleChatEngine` uses `httpx.AsyncClient(trust_env=False)` so system or environment proxies are ignored; the only outbound network calls made at request time are directly to the operator-configured `FS_LLM_BASE` address when `FS_CHAT_ENGINE=upstream`.
- **Call log:** One JSON line per HTTP call (excluding `/healthz` liveness probes), per WebSocket session, and per asynchronous transcription job run is written to `FS_LOG_PATH` with timestamp, job, engine label, serving `model`, optional `requested_model` and `aliased` (`true` when the incoming model name matched an entry in `FS_LLM_MODEL_ALIASES` or differed from the answering local model), numeric size counts, duration in milliseconds, outcome, status code (plus `ws_close_code` on WebSocket sessions), and short machine error code. Request text, response text, file names, query strings, and IP addresses are never written to `FS_LOG_PATH`. **Note:** `uvicorn`'s console access log prints client IP addresses and paths unless `--no-access-log` is passed, and `uvicorn`'s `uvicorn.error` logger also prints WebSocket handshake client addresses and request paths at `INFO` level. Always pass `--no-access-log --log-level warning` as shown below.
- **Authentication:** Optional ASCII bearer token via `FS_API_KEY`. Authentication is **off by default**; the default is intended for `127.0.0.1` or a trusted local network only. Set `FS_API_KEY` before exposing the port beyond localhost. When set, every route except `/healthz` requires `Authorization: Bearer <token>` (and `POST /v1/messages` also accepts `x-api-key: <token>` for Anthropic SDK clients; `/docs`, `/redoc`, and `/openapi.json` are disabled). Unauthorized WebSocket upgrades are rejected before handshake acceptance, which real ASGI servers (`uvicorn`) return as HTTP `403 Forbidden` (Starlette's `TestClient` surfaces the pre-accept close as `WebSocketDisconnect(code=1008)`). Standard browser `WebSocket` APIs cannot set an `Authorization` header; browser clients must connect through an authenticating same-origin proxy.

## Quick start (development with fake engines)

Requires **Python 3.10+** (traced against Python 3.11).

Bash / Linux / macOS:
```bash
pip install -r requirements.txt
FS_ENGINES=fake uvicorn gateway.app:app --host 127.0.0.1 --port 8100 --no-access-log --log-level warning
```

PowerShell (Windows):
```powershell
pip install -r requirements.txt
$env:FS_ENGINES = "fake"
uvicorn gateway.app:app --host 127.0.0.1 --port 8100 --no-access-log --log-level warning
```

To forward chat and `/v1/responses` to a running local `llama-server` while keeping fake engines for the other jobs:

```bash
FS_ENGINES=fake FS_CHAT_ENGINE=upstream FS_LLM_BASE=http://127.0.0.1:8080/v1 \
  uvicorn gateway.app:app --host 127.0.0.1 --port 8100 --no-access-log --log-level warning
```

`compose.yaml` provides optional local infrastructure containers (PostgreSQL with pgvector, Redis, and Azurite) on non-default ports for application integration testing.

## Interfaces

### 1. Language model: `POST /v1/chat/completions` and `GET /v1/models`

For applications using an Azure SDK with a configurable endpoint, see [local deployment chat](docs/browser-checks.md#connecting-an-azure-configurable-chat-client).

OpenAI Chat Completions shape supporting streaming (`stream: true`) and non-streaming calls, `tools` and `tool_choice` (`"auto"`, `"none"`, `"required"`, or a declared function), `response_format` with `json_schema`, and `usage` (`n` must be `1` or omitted).

- Enforces a per-request deadline (`FS_CHAT_DEADLINE_S`, or a shorter finite `X-Request-Deadline-Seconds` header) and propagates cancellation upstream on timeout or client disconnect.
- Strips reasoning output (`reasoning_content`, `reasoning`, and `<think>`, `<thinking>`, `<reasoning>`, `<thought>` tags in any letter case, including unclosed tags) out of `content`. In non-streaming responses, an orphan closing tag (such as `</think>` when the upstream template injected the opening tag) retroactively moves preceding text to `reasoning_content`; in streaming responses, the orphan closing tag itself is removed while text already streamed earlier cannot be recalled.
- Empty completions (including reasoning-only outputs): non-streaming calls and streams that close before emitting any chunk return HTTP `502` (`code: "empty_completion"`); streams that have already committed HTTP `200` and finish with no visible text or tool calls emit an in-band SSE error event (`code: "empty_completion"`) before `[DONE]`. In-band upstream `{"error": ...}` stream chunks are treated as errors rather than successes.
- Validates non-streaming `json_schema` outputs strictly offline with `jsonschema` (schemas are compiled and checked up front before calling the upstream model; external `$ref`/`$dynamicRef`/`$recursiveRef` URIs, unresolvable local `#` references, and invalid `$schema` declarations return HTTP `400`), retries **once** with the validation error, and returns HTTP `502` (`code: "schema_validation_failed"`) if the second attempt still fails.
- Validates non-streaming tool calls against declared tools (name in declared `tools`, `tool_choice` honoured including `"none"`, arguments parsing to a JSON object), sends an error back to the model **once**, and returns HTTP `502` (`code: "invalid_tool_call"`) on a second failure.

Request (illustrative):
```http
POST /v1/chat/completions HTTP/1.1
Content-Type: application/json

{
  "model": "local-model",
  "messages": [
    {"role": "developer", "content": "Reply with valid JSON matching the schema."},
    {"role": "user", "content": "Summarise the main proposal."}
  ],
  "max_completion_tokens": 256,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "proposal",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": false
      }
    }
  }
}
```

Response (`200 OK`, illustrative, with `X-Gateway-Adapted-Params` listing any applied adaptations):
```json
{
  "id": "chatcmpl-1",
  "object": "chat.completion",
  "created": 1764435600,
  "model": "example-local-llm",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "{\"summary\":\"Expand protected bike lanes on Main Street.\"}"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 38, "completion_tokens": 14, "total_tokens": 52}
}
```

`GET /v1/models` returns `{"object": "list", "data": [{"id": "...", "object": "model", "created": 0, "owned_by": "local"}]}`. When `FS_LLM_MODEL_ALIASES` is configured, alias names are appended to the list alongside the local model IDs, and requests using an alias are logged with both `requested_model` and `aliased: true`.

---

### 2. Responses subset: `POST /v1/responses`

Translates a strict, documented subset of the OpenAI Responses API onto the chat completions pipeline. Any field, content part type, tool type, or text format outside the list below returns HTTP `400`.

JSON-schema validation with single retry and tool-call validation with single retry apply to **non-streaming** requests only (matching `/v1/chat/completions`). When the upstream completion ends with `finish_reason: "length"`, non-streaming responses return `status: "incomplete"` with `incomplete_details: {"reason": "max_output_tokens"}` and streaming responses end with `response.incomplete`.

**Supported fields:**

| Field | Supported values |
|---|---|
| `model` | Optional printable ASCII string (<= 256 chars) |
| `input` | String, or non-empty list of: message items (`role` in `user`/`assistant`/`system`/`developer`, `content` as string or list of `input_text`/`output_text`/`text` parts), `function_call` items (`call_id`, `name`, `arguments`), or `function_call_output` items (`call_id`, `output`) |
| `instructions` | Optional string (prepended as a `system` message) |
| `tools` | Optional list of objects with `type: "function"`, `name`, and optional `description`, `parameters`, `strict` |
| `tool_choice` | Optional `"auto"`, `"none"`, `"required"`, or `{"type": "function", "name": "..."}` (must name a declared tool) |
| `text` | Optional `{"format": {"type": "text"}}` or `{"format": {"type": "json_schema", "name": "...", "schema": {...}, "strict"?, "description"?}}` |
| `temperature` | Optional number |
| `top_p` | Optional number |
| `max_output_tokens` | Optional positive integer (mapped to `max_tokens`) |
| `stream` | Optional boolean (`false` by default; when `true`, emits sequenced SSE events with `sequence_number`: `response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`/`response.output_text.delta`/`response.output_text.done`/`response.content_part.done` for text, `response.function_call_arguments.delta`/`response.function_call_arguments.done` for tool calls, `response.output_item.done`, and `response.completed`, `response.incomplete`, or `response.failed`) |

Unsupported fields (such as `previous_response_id`, `store`, `background`, `include`, `metadata`, `truncation`, `reasoning`, `reasoning_effort`, non-function tools like `web_search`, or `input_image` parts) return HTTP `400`.

Request (illustrative):
```http
POST /v1/responses HTTP/1.1
Content-Type: application/json

{
  "instructions": "Answer in one sentence.",
  "input": "What was decided about evening sessions?",
  "max_output_tokens": 64
}
```

Response (`200 OK`, illustrative):
```json
{
  "id": "resp_a1b2c3d4e5f60708",
  "object": "response",
  "created_at": 1764435600,
  "status": "completed",
  "model": "example-local-llm",
  "output": [
    {
      "id": "msg_112233445566",
      "type": "message",
      "status": "completed",
      "role": "assistant",
      "content": [
        {
          "type": "output_text",
          "text": "Evening sessions will start at 18:30 with childcare provided.",
          "annotations": []
        }
      ]
    }
  ],
  "output_text": "Evening sessions will start at 18:30 with childcare provided.",
  "usage": {"input_tokens": 22, "output_tokens": 11, "total_tokens": 33}
}
```

---

### 3. Embeddings: `POST /v1/embeddings` and `GET /v1/embeddings/info`

OpenAI Embeddings shape accepting a non-empty string, non-empty list of non-empty strings, non-empty list of non-negative integer token IDs, or non-empty list of token-ID lists. Unknown request fields return HTTP `400`.

- Token-ID inputs are decoded offline using the `tiktoken` encoding for the requested `model` name (for example `cl100k_base` for `text-embedding-3-large`). All locally cached `tiktoken` encodings are preloaded during warm-up (in a worker thread) and reported under `token_id_encodings` by `GET /v1/embeddings/info`. To populate `FS_TIKTOKEN_CACHE_DIR` once on an online machine, run:
  ```bash
  TIKTOKEN_CACHE_DIR=./tiktoken-cache python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); tiktoken.get_encoding('o200k_base')"
  ```
  Missing `tiktoken` or uncached encoding files return HTTP `503` without attempting network access; unknown model names or out-of-range token IDs return HTTP `400`. Decoding uses `tiktoken`'s `errors="replace"` behaviour, so token lists split inside a multi-byte UTF-8 sequence produce `U+FFFD` replacement characters.
- `dimensions`: shortens and L2 re-normalises vectors only when the served engine supports shortened output (`supports_matryoshka: true`). Zero-padding is never performed; requesting more dimensions than the engine's native size returns HTTP `400`.
- `encoding_format`: `"float"` (default, including when `null`) or `"base64"` (little-endian IEEE 754 float32).
- `input_type` (gateway extension): optional `"query"` or `"document"` for asymmetric retrieval models; returns HTTP `400` if the engine reports `supports_input_type: false`.
- `usage`: included only when the engine supplies real token counts; omitted otherwise (never estimated from whitespace).
- `GET /v1/embeddings/info` reports the served model, native dimensions, shortening support, loaded token-ID encodings, and limits so callers can refuse to mix vectors from incompatible models.

Request:
```http
POST /v1/embeddings HTTP/1.1
Content-Type: application/json

{
  "model": "text-embedding-3-large",
  "input": ["Radwege ausbauen", "Mehr Bäume pflanzen"],
  "dimensions": 16,
  "encoding_format": "float",
  "input_type": "query"
}
```

Response (`200 OK`, illustrative):
```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.12, -0.34, "... (16 floats)"]},
    {"object": "embedding", "index": 1, "embedding": [-0.08, 0.27, "... (16 floats)"]}
  ],
  "model": "fake-embed-1"
}
```

---

### 4. Finished recordings: `POST /v1/audio/transcriptions` and `/v1/audio/transcription-jobs`

Synchronous multipart endpoint (`POST /v1/audio/transcriptions`) implementing a documented subset of the OpenAI Audio Transcriptions shape (`file`, `language`, `response_format` in `json`/`verbose_json`/`text`, `timestamp_granularities[]` with `segment`/`word`), extended with optional form fields:

- `diarize` (`true`/`false`, default `false`): attach speaker labels to segments and words (requires `response_format=verbose_json`).
- `candidate_languages`: JSON array or comma-separated list (or repeated fields) of up to 10 candidate language codes.
- `phrase_list`: JSON array or newline-separated list (or repeated fields) of up to 500 custom terms.
- `min_speakers`, `max_speakers`: optional positive integer speaker bounds (require `diarize=true`).
- `display_name`: optional short label (up to 120 characters; rejected if longer) accepted only on `/v1/audio/transcription-jobs`.

Clients may supply a printable model name. The configured speech engine handles all requests. Unknown form fields (such as prompt or temperature), repeated single fields (including repeated `file`), file uploads under text field names, and incompatible combinations (`diarize=true` or `timestamp_granularities[]` with `response_format` set to `json` or `text`, or `min_speakers`/`max_speakers` without `diarize=true`) return HTTP `400`. In `verbose_json` responses, the emitted fields are `task`, `language`, `duration`, `text`, optional `model`, `segments` (always included in `verbose_json`, each with `id`, `start`, `end`, `text`, and optional `speaker`, `language`, `confidence`), optional `words`, and optional `speakers`.

Upload byte limits are enforced on `Content-Length` (rejecting oversize headers before parsing) and while streaming the multipart body (stopping after spooling at most the configured limit). On synchronous calls, the deadline covers both upload parsing and transcription. Both HTTP `413` (exceeding `FS_TRANSCRIPTION_SYNC_MAX_BYTES`) and HTTP `504` (exceeding `FS_TRANSCRIPTION_SYNC_DEADLINE_S`) include a message directing callers to the asynchronous job endpoints:

- `POST /v1/audio/transcription-jobs` -> `201 Created` (`Location` header + job summary; defaults `response_format` to `verbose_json`)
- `GET /v1/audio/transcription-jobs/{id}` -> status (`queued`, `running`, `succeeded`, `failed`, `cancelled`), progress, chunk count, and error
- `GET /v1/audio/transcription-jobs/{id}/result` -> transcript (`409` while not `succeeded`)
- `DELETE /v1/audio/transcription-jobs/{id}` -> cancels a `queued`/`running` job between chunks and returns `200` with `status: "cancelled"`, or deletes an already terminal job directory and returns `204`

Uploaded audio is deleted on every path (success, failure, cancellation, graceful shutdown, and startup recovery, including sweeping any stray sync files in `<FS_DATA_DIR>/tmp`). Job metadata (`job.json`) and formatted transcript results (`result.json`) remain on disk until removed with `DELETE /v1/audio/transcription-jobs/{id}`. Jobs that were `queued` or `running` when the gateway stopped are recovered on startup as `failed` with `code: "interrupted_by_restart"` (or `interrupted_by_shutdown` on graceful shutdown).

Request (`POST /v1/audio/transcription-jobs`, `multipart/form-data`):
```text
file=@recording.wav
diarize=true
candidate_languages=["de-DE","en-US"]
phrase_list=["Bürgerversammlung"]
timestamp_granularities[]=word
```

Response (`201 Created`, illustrative):
```json
{
  "id": "9f8c7b6a5d4e3f2a1b0c9d8e7f6a5b4c",
  "status": "queued",
  "display_name": "",
  "created_at": "2026-11-29T17:00:00Z",
  "updated_at": "2026-11-29T17:00:00Z",
  "started_at": null,
  "finished_at": null,
  "progress": 0.0,
  "chunks_completed": 0,
  "error": null,
  "options": {
    "language": null,
    "candidate_languages": ["de-DE", "en-US"],
    "phrase_list": ["Bürgerversammlung"],
    "diarize": true,
    "min_speakers": null,
    "max_speakers": null,
    "response_format": "verbose_json",
    "word_timestamps": true,
    "segment_timestamps": true
  }
}
```

---

### 5. Live speech: `GET /v1/realtime/transcription` (WebSocket)

Streaming WebSocket protocol accepting a JSON `session.update` (16 kHz mono 16-bit PCM, `candidate_languages`, `phrase_list`, `diarization`, optional `second_pass`), binary PCM frames, mid-session `session.update`, and clean `session.stop`. Emits `session.ready`, `transcript.partial`, `transcript.final`, `transcript.revised`, `speaker.updated`, `session.error`, and `session.closed`.

See [docs/live-protocol.md](docs/live-protocol.md) for the protocol specification, error-code and close-reason tables, back-pressure policies, parallel-session cap, and JSON examples.

Example initial message and server response:
```json
// Client -> Server
{
  "type": "session.update",
  "session": {
    "sample_rate": 16000,
    "channels": 1,
    "encoding": "pcm_s16le",
    "candidate_languages": ["de-DE", "en-US"],
    "phrase_list": ["Bürgerversammlung"],
    "diarization": true,
    "second_pass": true
  }
}
```

```json
// Server -> Client
{
  "type": "session.ready",
  "event_id": "evt_1",
  "session_id": "rt_0123456789ab",
  "session": {
    "sample_rate": 16000,
    "channels": 1,
    "encoding": "pcm_s16le",
    "candidate_languages": ["de-DE", "en-US"],
    "phrase_list": ["Bürgerversammlung"],
    "diarization": true,
    "second_pass": true
  },
  "model": "fake-realtime-stt-1",
  "limits": {
    "max_sessions": 4,
    "max_queue_frames": 32,
    "backpressure_policy": "drop_oldest",
    "max_frame_bytes": 65536,
    "init_timeout_s": 15.0,
    "stop_flush_timeout_s": 10.0
  }
}
```

---

### 6. Personal data: `POST /v1/pii/analyze` and `POST /v1/pii/anonymize`

Follows Microsoft Presidio's open REST shapes (unknown top-level fields return HTTP `400`):

- `POST /v1/pii/analyze`: takes `text`, `language`, optional `entities` filter (an empty list `[]` means all supported categories, matching Presidio; unknown categories return HTTP `400`), optional `score_threshold` (`0.0` to `1.0`, applied before span merging), and optional `offset_unit` (`"codepoint"` default, or `"utf16"`). Long texts are split into overlapping chunks (`FS_PII_CHUNK_CHARS`, `FS_PII_CHUNK_OVERLAP_CHARS`) and deduplicated per entity type so entities spanning a chunk cut whose length does not exceed `FS_PII_CHUNK_OVERLAP_CHARS` are preserved; strictly contained same-type duplicates are dropped, while partially overlapping same-type spans and overlapping detections of different types are preserved. Engine scores are returned unmodified.
- `POST /v1/pii/anonymize`: takes `text`, `analyzer_results` (up to `10000` spans), `anonymizers` (operators `replace`, `redact`, `mask`, `hash` with `sha256`/`sha512` and optional `salt`, and `keep`; without `salt`, `hash` produces an unsalted deterministic pseudonym), and optional `offset_unit`. Overlapping submitted spans (nested, partial, or chained) are merged into one union span `[min_start, max_end)`. Each overlapping span's configured operator is ranked by hiding strength: full-hiding (`redact`, `replace`, `hash`, or a `mask` covering the full span) beats partial-hiding (`mask` with `chars_to_mask > 0`), which beats non-hiding (`keep`, or `mask` with `chars_to_mask == 0`). Within the highest strength tier present, the highest-scoring span wins (ties broken by longer span, earlier start, then entity type). When a multi-span overlap has a hiding `mask` winner, the entire union is masked so no character of any submitted hiding span remains in clear text. Returned `items` are sorted in ascending text order.

#### Offset units: worked example with umlauts and an emoji

By default, `start` and `end` are **Python string indices (Unicode code points)** where `text[start:end]` slices the exact matched span. Callers using JavaScript, Java, or .NET string indices can pass `"offset_unit": "utf16"` to receive exact UTF-16 code-unit offsets.

Consider this 66-code-point string:

```text
Hallo Jürgen Müller 😀, ruf +49 30 123456 oder info@example.org an.
```

- `ü` (`U+00FC`) is in the Basic Multilingual Plane: **1 code point** and **1 UTF-16 code unit**.
- `😀` (`U+1F600`, at Python index `20`) is a supplementary character: **1 code point** and **2 UTF-16 code units** (a surrogate pair). Every offset after index `20` shifts by `+1` in UTF-16:

| Entity | Matched text | `offset_unit: "codepoint"` (`[start, end)`) | `offset_unit: "utf16"` (`[start, end)`) |
|---|---|---|---|
| `PERSON` | `Jürgen Müller` | `[6, 19)` | `[6, 19)` |
| `PHONE_NUMBER` | `+49 30 123456` | `[27, 40)` | `[28, 41)` |
| `EMAIL_ADDRESS` | `info@example.org` | `[46, 62)` | `[47, 63)` |

Request:
```http
POST /v1/pii/analyze HTTP/1.1
Content-Type: application/json

{
  "text": "Hallo Jürgen Müller 😀, ruf +49 30 123456 oder info@example.org an.",
  "language": "de",
  "offset_unit": "codepoint"
}
```

Response (`200 OK`):
```json
[
  {"entity_type": "PERSON", "start": 6, "end": 19, "score": 0.87},
  {"entity_type": "PHONE_NUMBER", "start": 27, "end": 40, "score": 0.95},
  {"entity_type": "EMAIL_ADDRESS", "start": 46, "end": 62, "score": 0.99}
]
```

---

### 7. Translation: `POST /v1/translate`, `POST /v1/detect`, `GET /v1/languages`

Follows the LibreTranslate REST shape accepting both `application/json` and `application/x-www-form-urlencoded` bodies (`q` as string or list of strings, `source` as `"auto"` default or exact supported language code, `target`, `format` in `"text"`/`"html"`), returning `detectedLanguage` with confidence on the `[0.0, 1.0]` probability scale.

Differences from LibreTranslate's upstream server:
- Confidence is reported on `[0.0, 1.0]` rather than `0..100`.
- `source` defaults to `"auto"` when omitted, and empty `q` strings return `200` unchanged.
- Unknown fields (including `alternatives` and body `api_key`) return HTTP `400`; authentication uses `Authorization: Bearer <token>`.
- Unsupported regional or script variants (such as `en-GB` or `zh-Hant` when the engine lists only `en` or `zh`) return HTTP `400` rather than being reduced silently, and `LanguageInfo.targets` pair restrictions are enforced.

Guards enforced above the engine:
- Texts without alphabetic characters (numbers, punctuation, whitespace, emoji, and for `format: "html"`, evaluated after stripping HTML tags) are returned unchanged without calling the engine.
- With `source: "auto"`, if detection matches `target` with confidence `>= 0.9` on at least 20 visible characters, the input is returned unchanged without invoking `translate()`.
- Outputs are checked against empty results, unchanged long prose in another language (ignoring URLs, emails, paths, code lists, addresses, and proper name lists, and checking whether an explicit-source input is already in the target language), and runaway expansion (measured against UTF-8 byte length of the visible source text so Chinese and other logographic scripts expand cleanly; for `format: "html"`, raw markup length is also bounded and unexpected `<script>` or `<style>` elements are rejected). When one or more items fail verification, the gateway returns HTTP `502` with `failed_items` **and** `translatedText` holding the successful translations and `null` at failed positions so valid batch items are not discarded.

Request:
```http
POST /v1/translate HTTP/1.1
Content-Type: application/json

{
  "q": "Guten Tag zusammen.",
  "source": "auto",
  "target": "en",
  "format": "text"
}
```

Response (`200 OK`):
```json
{
  "translatedText": "[de->en] Guten Tag zusammen.",
  "detectedLanguage": {"language": "de", "confidence": 0.95}
}
```

---

### 8. Images: `POST /v1/images/generations`

OpenAI image generation shape (unknown fields return HTTP `400`). Unless `FS_IMAGES_ENGINE` is configured, answers HTTP `501`:

Request:
```http
POST /v1/images/generations HTTP/1.1
Content-Type: application/json

{
  "prompt": "Diagram of a town square with bicycle lanes",
  "size": "1024x1024"
}
```

Response (`501 Not Implemented` by default):
```json
{
  "error": {
    "message": "Image generation is not configured on this gateway (image generation belongs to the workstation tier).",
    "type": "not_implemented_error",
    "code": "engine_not_configured"
  }
}
```

---

### 9. Health, status, and warm-up: `GET /healthz`, `GET /status`, `POST /admin/warm`

- `GET /healthz`: unauthenticated liveness check (`{"status": "alive"}`).
- `GET /status`: runs a live health probe (bounded by `FS_HEALTH_PROBE_TIMEOUT_S`) against every configured engine and returns all seven job slots: `chat`, `embeddings`, `transcription`, `realtime_transcription`, `pii`, `translation`, and `images`. Reports `"engine"` (`"fake engine"`, `"openai-compatible upstream"`, or `"not configured"`), `"warmed"`, `"probe_ok"`, `"available"` (`true` only when configured, warmed, and the probe succeeded), `"model"`, `"limits"`, and `"checked_at"`.
- `POST /admin/warm`: warms all configured engines or a named subset (`{"jobs": ["chat", "pii"]}`; valid names are the seven job slots listed above). Re-warming an already-warmed engine that temporarily fails reports the failure without taking the serving engine out of service.

Request:
```http
GET /status HTTP/1.1
```

Response (`200 OK`, shortened example showing 2 of the 7 job slots with `FS_ENGINES=fake` after warm-up):
```json
{
  "status": "ok",
  "auth_enabled": false,
  "auth_note": "disabled (default is for a trusted local network only)",
  "jobs": {
    "chat": {
      "configured": true,
      "engine": "fake engine",
      "fake": true,
      "warmed": true,
      "probe_ok": true,
      "available": true,
      "model": "fake-chat-1",
      "limits": {"deadline_s": 120.0},
      "error": null,
      "checked_at": "2026-11-29T17:00:00Z"
    },
    "images": {
      "configured": false,
      "engine": "not configured",
      "fake": false,
      "warmed": false,
      "probe_ok": false,
      "available": false,
      "model": null,
      "limits": {"deadline_s": 180.0},
      "error": null,
      "checked_at": null
    }
  }
}
```

---

### 10. Anthropic Messages subset: `POST /v1/messages`

Translates a minimal non-streaming subset of the Anthropic Messages API onto the chat completions pipeline so Anthropic-only routes in existing platforms (such as Pol.is collective statements and Claude narrative reports via `ANTHROPIC_BASE_URL`) can run against a local model server.

- **Authentication:** When `FS_API_KEY` is set, accepts either `x-api-key: <token>` (sent by `@anthropic-ai/sdk`) or `Authorization: Bearer <token>`.
- **Supported fields:** `model` (required, supports `FS_LLM_MODEL_ALIASES`), `max_tokens` (required positive integer), `messages` (roles `user`/`assistant`, string content or `{"type": "text", "text": "..."}` blocks), `system` (optional string or `text` blocks), `temperature`, `top_p`, `stop_sequences`, `stream` (must be `false` or omitted), `output_config` (`effort` mapped to `reasoning_effort` when `FS_LLM_FORWARD_REASONING_EFFORT=true`; `format: {"type": "json_schema", "schema": {...}}` validated strictly offline with one retry), `thinking` (dropped and noted in `X-Gateway-Adapted-Params`), and `metadata` (dropped and noted in `X-Gateway-Adapted-Params`).
- **Unsupported features:** Streaming (`stream: true`), `tools`, `tool_choice`, image/document content blocks, and unknown top-level fields return HTTP `400` in Anthropic's error envelope `{"type": "error", "error": {"type": "...", "message": "..."}}`.
- **Call logging:** Recorded under `job: "anthropic_messages"` with `requested_model`, serving `model`, and `aliased`.

---

### 11. Ollama chat subset: `POST /api/chat` and `GET /api/tags`

Translates non-streaming Ollama chat requests onto the chat completions pipeline so clients configured with `OLLAMA_HOST` (such as Pol.is `delphi/umap_narrative/topic_naming.py` with `LLM_PROVIDER=ollama`) can use the gateway without running a separate Ollama daemon.

- `GET /api/tags`: returns `{"models": [{"name": "...", "model": "...", "modified_at": "...", "size": 0, "digest": "", "details": {}}]}` in compact JSON listing available local chat models plus configured `FS_LLM_MODEL_ALIASES`.
- `POST /api/chat`: supports `model` (required), `messages` (roles `system`/`user`/`assistant` with string content; empty `system` messages are dropped and noted in `X-Gateway-Adapted-Params`), `stream` (must be `false` or omitted), `options` (`temperature`, `top_p`, `num_predict` -> `max_tokens`, `stop`, `seed`; other `options.*` keys dropped and noted), `format` (`""`, `"json"`, or a JSON Schema object validated strictly offline with one retry), `keep_alive` (dropped and noted), and `think` (effort string forwarded or dropped and noted).
- **Unsupported features:** Streaming, non-empty tool lists, image inputs, and unknown top-level fields return HTTP `400` in flat `{"error": "...", "code": "..."}` format (parsed by `ollama.ResponseError`).
- **Call logging:** Recorded under `job: "ollama"` with `requested_model`, serving `model`, and `aliased`.

## Parameter adaptations

No request parameter is rewritten silently. Strict routes (`/v1/responses`, `/v1/messages`, `/api/chat`, `/v1/embeddings`, `/v1/audio/transcriptions*`, `/v1/pii/*`, `/v1/translate`, `/v1/detect`, `/v1/images/generations`, `/admin/warm`) reject unknown fields with HTTP `400`. Applied adaptations on `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`, and `/v1/embeddings` are reported in the `X-Gateway-Adapted-Params` response header and summarised below:

| Route(s) | Incoming parameter | Gateway behaviour | Reason |
|---|---|---|---|
| `/v1/chat/completions`, `/v1/responses` | `messages[].role: "developer"` | Rewritten to `"system"` | Local Jinja chat templates in `llama-server` and LM Studio expect `"system"`. |
| `/v1/chat/completions` | `max_completion_tokens` | Rewritten to `max_tokens` (HTTP 400 if both are sent with different values) | Local OpenAI-compatible servers use `max_tokens`. |
| `/v1/responses` | `max_output_tokens` | Mapped to `max_tokens` | Translated to Chat Completions parameter name. |
| `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat` | `model` | Mapped through `FS_LLM_MODEL_ALIASES` first (explicit target or `*`/empty for the default local model), then `FS_LLM_MODEL` if set, else matching upstream model or first non-embedding upstream model; response `model` reports the actual answering model and `calls.jsonl` logs `requested_model` + `aliased` | Lets unmodified platforms request hosted model IDs while keeping local model identity explicit. |
| `/v1/chat/completions` | `store`, `metadata`, `service_tier`, `prompt_cache_key`, `safety_identifier`, `verbosity` | Dropped before forwarding upstream (`/v1/responses` rejects these with HTTP 400) | Hosted-service metadata fields not understood by local servers. |
| `/v1/chat/completions` | `reasoning_effort` | Forwarded by default; dropped only if `FS_LLM_FORWARD_REASONING_EFFORT=false` (`/v1/responses` rejects it with HTTP 400) | Recent `llama-server` builds accept `reasoning_effort`; older servers may reject it. |
| `/v1/messages` | `output_config.effort`, `output_config.format`, `thinking`, `metadata` | `effort` mapped to `reasoning_effort` (if enabled), `json_schema` format validated offline with one retry, `thinking` and `metadata` dropped | Translates Anthropic Messages controls onto local OpenAI-compatible chat completions. |
| `/api/chat` | empty `system` message, `options.*`, `format`, `keep_alive`, `think` | Empty `system` message dropped; `options.num_predict` mapped to `max_tokens`; `format` mapped to `response_format`; `keep_alive`, `think`, and unsupported `options.*` dropped | Matches `ollama` client shapes (including Pol.is topic naming) on local OpenAI-compatible servers. |
| `/v1/embeddings` | `input` as token-ID list(s) | Decoded offline via preloaded `tiktoken` for requested `model` before calling the local embedding engine | Local embedding engines use their own tokenizers, not OpenAI BPE IDs. |
| `/v1/embeddings` | `model` | Response `model` reports the served local embedding model, not the requested alias | Prevents callers from silently mixing vectors from different embedding spaces. |

## Configuration reference

All configuration is supplied through `FS_*` environment variables (empty values fall back to their defaults):

| Variable | Default | Description |
|---|---|---|
| `FS_ENGINES` | `none` | Group selector for the six core jobs (`none` or `fake`). Never enables `images`. |
| `FS_CHAT_ENGINE` | inherits `FS_ENGINES` | Chat engine: `none`, `upstream`, or `fake`. |
| `FS_EMBEDDINGS_ENGINE` | inherits `FS_ENGINES` | Embeddings engine accepts `none`, `fake` or `local`. |
| `FS_TRANSCRIPTION_ENGINE` | inherits `FS_ENGINES` | Batch/sync audio transcription engine accepts `none`, `fake` or `whisper`. |
| `FS_REALTIME_ENGINE` | inherits `FS_ENGINES` | Live WebSocket speech engine: `none` or `fake`. |
| `FS_PII_ENGINE` | inherits `FS_ENGINES` | Personal data engine accepts `none`, `fake` or `gliner`. |
| `FS_TRANSLATION_ENGINE` | inherits `FS_ENGINES` | Translation engine: `none` or `fake`. |
| `FS_IMAGES_ENGINE` | `none` | Image generation engine: `none` or `fake`. |
| `FS_LLM_BASE` | `http://127.0.0.1:8080/v1` | Base URL of the upstream OpenAI-compatible server when `FS_CHAT_ENGINE=upstream`. |
| `FS_LLM_MODEL` | `""` | Explicit upstream model ID; when empty, uses the requested ID if listed or the first non-embedding model from `/models`. |
| `FS_LLM_MODEL_ALIASES` | `""` | Optional map from incoming model names (for example `gpt-4o`, `claude-opus-4-8`, `llama3.1:8b`) to local model IDs (`*` or empty maps to the default local model). Accepts a JSON object (`{"gpt-4o":"*"}`) or comma-separated `alias=target` entries (`gpt-4o=*,claude-opus-4-8=qwen3-local`). |
| `FS_LLM_API_KEY` | `""` | Optional bearer token sent to `FS_LLM_BASE`. |
| `FS_LLM_FORWARD_REASONING_EFFORT` | `true` | Forward `reasoning_effort` upstream on `/v1/chat/completions` (`false` drops it and records the drop in `X-Gateway-Adapted-Params`). |
| `FS_API_KEY` | `""` | Optional ASCII bearer token required on all routes except `/healthz` (`POST /v1/messages` also accepts `x-api-key`; `/docs`, `/redoc`, `/openapi.json` are disabled). Empty = auth disabled (trusted local network only). |
| `FS_WARM_ON_STARTUP` | `true` | Warm all configured engines during gateway startup and retry failed warm-ups every `FS_RETRY_AFTER_S` seconds (`false` requires `POST /admin/warm`). |
| `FS_WARMUP_TIMEOUT_S` | `60.0` | Timeout in seconds per engine during startup or `/admin/warm`. |
| `FS_HEALTH_PROBE_TIMEOUT_S` | `5.0` | Timeout in seconds per engine during `GET /status` probes and bounded engine lifecycle calls. |
| `FS_RETRY_AFTER_S` | `5` | `Retry-After` header value and background re-warm interval in seconds on HTTP `503` before warm-up. |
| `FS_DATA_DIR` | `data` | Directory for persisted transcription job state and temporary uploads. |
| `FS_LOG_PATH` | `<FS_DATA_DIR>/calls.jsonl` | Path to the JSONL metadata call log. |
| `FS_TIKTOKEN_CACHE_DIR` | `""` | Optional local directory containing pre-cached `tiktoken` BPE files loaded offline during warm-up. |
| `FS_CHAT_DEADLINE_S` | `120.0` | Per-request deadline in seconds for `/v1/chat/completions`, `/v1/models`, `/v1/responses`, `/v1/messages`, `/api/chat`, and `/api/tags`. |
| `FS_EMBEDDINGS_DEADLINE_S` | `30.0` | Per-request deadline in seconds for `/v1/embeddings`. |
| `FS_EMBED_MAX_BATCH_SIZE` | `128` | Maximum inputs per `/v1/embeddings` batch. |
| `FS_EMBED_MAX_ITEM_CHARS` | `32000` | Maximum characters per item in `/v1/embeddings`. |
| `FS_EMBED_MAX_TOTAL_CHARS` | `256000` | Maximum combined characters per `/v1/embeddings` request. |
| `FS_TRANSCRIPTION_SYNC_DEADLINE_S` | `60.0` | Maximum duration in seconds for synchronous `/v1/audio/transcriptions` (upload + transcription). |
| `FS_TRANSCRIPTION_SYNC_MAX_BYTES` | `10485760` | Maximum upload size (10 MiB) for synchronous `/v1/audio/transcriptions`. |
| `FS_TRANSCRIPTION_JOB_DEADLINE_S` | `3600.0` | Maximum runtime in seconds per asynchronous transcription job. |
| `FS_TRANSCRIPTION_JOB_MAX_BYTES` | `524288000` | Maximum upload size (500 MiB) for asynchronous transcription jobs. |
| `FS_REALTIME_MAX_SESSIONS` | `4` | Maximum concurrent WebSocket connections on `/v1/realtime/transcription`. |
| `FS_REALTIME_MAX_QUEUE_FRAMES` | `32` | Bounded audio frame queue depth per live WebSocket session. |
| `FS_REALTIME_BACKPRESSURE_POLICY` | `drop_oldest` | Action when the per-session audio queue is full: `drop_oldest` or `close`. |
| `FS_REALTIME_MAX_FRAME_BYTES` | `65536` | Maximum binary PCM frame size in bytes on `/v1/realtime/transcription`. |
| `FS_REALTIME_INIT_TIMEOUT_S` | `15.0` | Maximum seconds to wait for the initial `session.update` after connecting to `/v1/realtime/transcription`. |
| `FS_REALTIME_STOP_FLUSH_TIMEOUT_S` | `10.0` | Maximum seconds to wait for queued audio drain on mid-session `session.update` or pending utterances on `session.stop`. |
| `FS_PII_DEADLINE_S` | `30.0` | Per-request deadline in seconds for `/v1/pii/analyze` and `/v1/pii/anonymize`. |
| `FS_PII_CHUNK_CHARS` | `1200` | Chunk window length in Unicode code points for long PII inputs. |
| `FS_PII_CHUNK_OVERLAP_CHARS` | `200` | Overlap in Unicode code points between consecutive PII chunks. |
| `FS_PII_MAX_CHARS` | `100000` | Maximum characters accepted by `/v1/pii/analyze` and `/v1/pii/anonymize`. |
| `FS_TRANSLATION_DEADLINE_S` | `45.0` | Per-request deadline in seconds for `/v1/translate` and `/v1/detect`. |
| `FS_TRANSLATE_PARALLEL` | `2` | App-wide maximum concurrent engine language-detection and translation calls. |
| `FS_TRANSLATE_MAX_BATCH_SIZE` | `50` | Maximum items in a `/v1/translate` batch. |
| `FS_TRANSLATE_MAX_ITEM_CHARS` | `10000` | Maximum characters per `/v1/translate` or `/v1/detect` item. |
| `FS_TRANSLATE_MAX_TOTAL_CHARS` | `100000` | Maximum combined characters per `/v1/translate` batch. |
| `FS_TRANSLATE_UNCHANGED_MIN_CHARS` | `25` | Minimum visible translatable prose length at which an identical output in another language fails verification. |
| `FS_TRANSLATE_MAX_EXPANSION_RATIO` | `4.0` | Maximum output-to-source expansion ratio (applied to UTF-8 byte length of the visible source) before translation verification fails. |
| `FS_TRANSLATE_MAX_EXPANSION_FLOOR_CHARS` | `80` | Character floor applied alongside `FS_TRANSLATE_MAX_EXPANSION_RATIO` so short inputs do not false-positive. |
| `FS_IMAGES_DEADLINE_S` | `180.0` | Per-request deadline in seconds for `/v1/images/generations`. |

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

See [tests/README.md](tests/README.md) for what the offline test suite verifies, its built-in per-test timeout watchdog, and what remains untested until real engines are integrated. See [docs/platform-ai-tests.md](docs/platform-ai-tests.md) for the low-memory integration test plan covering upstream Consul Democracy (`2.6.1`) and upstream Pol.is (`edge`).
