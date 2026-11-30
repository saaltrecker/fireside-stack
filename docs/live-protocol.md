# Live Speech WebSocket Protocol (`/v1/realtime/transcription`)

Endpoint: `GET /v1/realtime/transcription` (WebSocket upgrade).

## Authentication

When `FS_API_KEY` is configured, the upgrade request must include `Authorization: Bearer <token>`. Unauthorized connections are closed before accepting the WebSocket handshake:

- On a real ASGI server (such as `uvicorn`), closing before `accept()` rejects the HTTP upgrade with **HTTP `403 Forbidden`** (no WebSocket frames are exchanged).
- In Starlette's `TestClient`, the same pre-accept `websocket.close(code=1008)` message is raised as `WebSocketDisconnect(code=1008)`.
- Standard browser `WebSocket` APIs cannot set a custom `Authorization` header on upgrade requests; browser clients requiring authentication must connect through an authenticating same-origin proxy.

## Audio format

Binary frames must carry **headerless raw PCM**:
- Sample rate: `16000` Hz (integer)
- Channels: `1` (mono, integer)
- Encoding: `pcm_s16le` (16-bit signed little-endian integer; `32 bytes = 1 ms`)
- Frame byte length: even integer, at most `FS_REALTIME_MAX_FRAME_BYTES` (default `65536` bytes)

The first non-empty binary frame is checked against common container magic headers (`WAV`/`RIFF`, `OGG`, `WebM`/`Matroska`, ID3-tagged `MP3`, `FLAC`, and `MP4`/`M4A` `ftyp`) before frame size and parity checks. Detection is **non-recoverable**: the server sends `session.error` (`code: "invalid_audio_format"`, `recoverable: false`) followed by `session.closed` (`reason: "invalid_audio_format"`) and closes the socket with code `1003` so the remainder of a container stream is never fed as PCM. Oversized or odd-length binary frames are rejected individually with a recoverable `session.error` (`frame_too_large` or `invalid_audio_format`) and are not counted in `audio_bytes` or `audio_ms`.

## Session lifecycle

1. Client connects via WebSocket.
2. If the engine is unconfigured (`code: "engine_not_configured"`, close `1011`), not warmed up (`code: "engine_not_ready"`, close `1013`, includes `retry_after_s`), or active sessions have reached `FS_REALTIME_MAX_SESSIONS` (`code: "max_sessions_exceeded"`, close `1013`, includes `retry_after_s`), the server sends `session.error` followed by `session.closed` and closes the socket.
3. Client must send an initial JSON `session.update` configuring the session within `FS_REALTIME_INIT_TIMEOUT_S` (default `15.0`s). Unknown config fields or a non-object `session` field return a recoverable `invalid_session_config` error. Sending `session.stop` before `session.update` closes the session cleanly with `session.closed` (`reason: "client_stop"`) and code `1000`. If the timer expires, the server sends `init_timeout`, `session.closed` (`reason: "init_timeout"`), and closes with code `1008`.
4. Server opens the engine session (bounded by `FS_HEALTH_PROBE_TIMEOUT_S` and interruptible by disconnect) and sends `session.ready`.
5. Client streams binary PCM frames. Server emits `transcript.partial`, `transcript.final`, optional `transcript.revised`, and optional `speaker.updated`.
6. Client may send `session.update` again during the session to update `candidate_languages` and/or `phrase_list`. The gateway waits up to `FS_REALTIME_STOP_FLUSH_TIMEOUT_S` for already-queued frames to be pushed to the engine under the previous configuration before calling `session.update_config(...)` and confirming with `session.ready` (`"updated": true`); engine-side buffered events may still arrive asynchronously. If the drain times out, the configuration is **not** changed and a recoverable `update_drain_timeout` error is sent. Audio format fields (`sample_rate`, `channels`, `encoding`) and mode flags (`diarization`, `second_pass`) cannot be changed mid-session.
7. Client sends `{"type": "session.stop"}`. The server waits within `FS_REALTIME_STOP_FLUSH_TIMEOUT_S` for queue space (without evicting queued frames) and flushes any pending utterance, then sends `session.closed` (`reason: "client_stop"`) and closes the socket with code `1000`. If flushing exceeds the timeout, the server sends `stop_flush_timeout` (`recoverable: false`), `session.closed` (`reason: "stop_flush_timeout"`), and closes with code `1013`.
8. If an engine call raises an error, emits a non-recoverable `session.error`, or times out, the server closes the session with `session.closed` and code `1011` (after sending `session.error` for unhandled exceptions or timeouts).
9. If the client disconnects unexpectedly or the server cancels the session on shutdown, the server releases the parallel-session slot immediately (before awaiting cleanup), cancels active session tasks with a bounded timeout, calls `session.close()` with a bounded timeout, and records `outcome: "cancelled"` (`status_code: 499`, `ws_close_code: null`) in the call log.

## Back-pressure

Each session holds a bounded `asyncio.Queue` of at most `FS_REALTIME_MAX_QUEUE_FRAMES` (default `32`) binary frames. When the client sends faster than the engine reads and the queue is full:

- `FS_REALTIME_BACKPRESSURE_POLICY=drop_oldest` (default): the oldest queued frame is evicted, the newest frame is enqueued, `dropped_frames` and `dropped_bytes` are incremented, the engine's cumulative timeline is advanced via `skip_audio(dropped_bytes)`, and a recoverable `session.error` (`code: "backpressure_dropped"`, carrying `dropped_frames`, `dropped_bytes`, and `dropped_ms`) is sent (throttled to at most once every `0.5`s during a sustained burst so overload notifications do not saturate the socket).
- `FS_REALTIME_BACKPRESSURE_POLICY=close`: a non-recoverable `session.error` (`code: "backpressure_overflow"`, carrying `dropped_frames`, `dropped_bytes`, `dropped_ms`) and `session.closed` (`reason: "backpressure_overflow"`) are sent, and the connection is closed with code `1013`.

## Client -> Server messages

### `session.update` (initial)

```json
{
  "type": "session.update",
  "session": {
    "sample_rate": 16000,
    "channels": 1,
    "encoding": "pcm_s16le",
    "candidate_languages": ["de-DE", "en-US"],
    "phrase_list": ["Bürgerversammlung", "Haushaltsplan"],
    "diarization": true,
    "second_pass": true
  }
}
```

Defaults when omitted in the initial `session` object: `sample_rate: 16000`, `channels: 1`, `encoding: "pcm_s16le"`, `candidate_languages: []`, `phrase_list: []`, `diarization: true`, `second_pass: false`.

### `session.update` (mid-session language or phrase-list change)

```json
{
  "type": "session.update",
  "session": {
    "candidate_languages": ["en-US"],
    "phrase_list": ["TownHall"]
  }
}
```

### `session.stop`

```json
{
  "type": "session.stop"
}
```

## Server -> Client events

Every server event carries `type`, a per-session monotonic `event_id` (`evt_1`, `evt_2`, ...), and `session_id`. Engine payloads cannot overwrite these envelope fields.

### `session.ready`

Sent after initial `session.update` and again with `"updated": true` after a mid-session `session.update`.

```json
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

### `transcript.partial`

Changing hypothesis for the utterance currently in progress. When `diarization: true`, `speaker` is `"unknown"` until a provisional speaker label exists; when `diarization: false`, `speaker` is `null` and `speaker_provisional` is `false`.

```json
{
  "type": "transcript.partial",
  "event_id": "evt_2",
  "session_id": "rt_0123456789ab",
  "utterance_id": "utt_1",
  "text": "Guten Tag",
  "start_ms": 0,
  "duration_ms": 256,
  "speaker": "unknown",
  "speaker_provisional": true,
  "language": "de-DE"
}
```

### `transcript.final`

Completed live utterance on the cumulative audio-byte timeline (`start_ms` and `duration_ms` in integer milliseconds from session start). `confidence` is `null` if the engine does not produce one; `words` is omitted or `null` if unavailable.

```json
{
  "type": "transcript.final",
  "event_id": "evt_3",
  "session_id": "rt_0123456789ab",
  "utterance_id": "utt_1",
  "text": "Guten Tag zusammen",
  "start_ms": 0,
  "duration_ms": 1024,
  "language": "de-DE",
  "confidence": 0.91,
  "speaker": "provisional_1",
  "speaker_provisional": true,
  "words": [
    {"word": "Guten", "start_ms": 0, "end_ms": 340, "confidence": 0.93},
    {"word": "Tag", "start_ms": 340, "end_ms": 620, "confidence": 0.90},
    {"word": "zusammen", "start_ms": 620, "end_ms": 1024, "confidence": 0.90}
  ]
}
```

### `transcript.revised`

Emitted when `second_pass: true` and an offline pass replaces the text of a previously finalised utterance. Reuses the exact `utterance_id` from `transcript.final`.

```json
{
  "type": "transcript.revised",
  "event_id": "evt_4",
  "session_id": "rt_0123456789ab",
  "utterance_id": "utt_1",
  "text": "Guten Tag zusammen.",
  "language": "de-DE",
  "confidence": 0.96,
  "words": [
    {"word": "Guten", "start_ms": 0, "end_ms": 340, "confidence": 0.97},
    {"word": "Tag", "start_ms": 340, "end_ms": 620, "confidence": 0.95},
    {"word": "zusammen.", "start_ms": 620, "end_ms": 1024, "confidence": 0.96}
  ]
}
```

### `speaker.updated`

Emitted when a provisional speaker label becomes stable (`action: "stabilized"`) or when two labels are merged (`action: "merged"`).

Stabilisation example (emitted by both fake and real diarisation engines):
```json
{
  "type": "speaker.updated",
  "event_id": "evt_5",
  "session_id": "rt_0123456789ab",
  "action": "stabilized",
  "speaker": "speaker_1",
  "previous_speaker": "provisional_1",
  "utterance_ids": ["utt_1"]
}
```

Merge example (reserved in the engine contract for real diarisation engines; not emitted by the current fake engine):
```json
{
  "type": "speaker.updated",
  "event_id": "evt_9",
  "session_id": "rt_0123456789ab",
  "action": "merged",
  "speaker": "speaker_1",
  "merged_from": "speaker_3",
  "utterance_ids": ["utt_4", "utt_5"]
}
```

### `session.error`

Recoverable errors (`recoverable: true`) leave the session open; non-recoverable errors (`recoverable: false`) are followed by `session.closed`.

```json
{
  "type": "session.error",
  "event_id": "evt_6",
  "session_id": "rt_0123456789ab",
  "error": {
    "code": "backpressure_dropped",
    "message": "Audio input exceeded bounded queue; oldest queued frame was dropped.",
    "recoverable": true,
    "dropped_frames": 1,
    "dropped_bytes": 64,
    "dropped_ms": 2
  }
}
```

#### Error codes

| `error.code` | `recoverable` | Extra fields | Cause |
|---|---|---|---|
| `engine_not_configured` | `false` | none | No realtime transcription engine configured. |
| `engine_not_ready` | `false` | `retry_after_s` | Realtime engine is not warmed up yet. |
| `max_sessions_exceeded` | `false` | `retry_after_s` | Active sessions reached `FS_REALTIME_MAX_SESSIONS`. |
| `init_timeout` | `false` | none | Initial `session.update` was not sent within `FS_REALTIME_INIT_TIMEOUT_S`. |
| `session_not_initialized` | `true` | none | Audio or unexpected control message sent before initial `session.update`. |
| `invalid_json` | `true` | none | Text control message could not be parsed as JSON. |
| `invalid_message` | `true` | none | Text control message was valid JSON but not a JSON object. |
| `invalid_session_config` | `true` | none | Unsupported field, invalid audio parameter, or locked field changed mid-session. |
| `unsupported_message` | `true` | none | Control message `type` is not `session.update` or `session.stop`. |
| `frame_too_large` | `true` | none | Binary frame exceeded `FS_REALTIME_MAX_FRAME_BYTES`. |
| `invalid_audio_format` | `true` (odd length) / `false` (container header) | none | Odd byte length for 16-bit PCM, or container magic header detected on first non-empty audio frame. |
| `backpressure_dropped` | `true` | `dropped_frames`, `dropped_bytes`, `dropped_ms` | Queue full under `drop_oldest`; oldest frame evicted and timeline advanced. |
| `backpressure_overflow` | `false` | `dropped_frames`, `dropped_bytes`, `dropped_ms` | Queue full under `close`; session terminated. |
| `update_drain_timeout` | `true` | none | Queued audio did not drain before mid-session `session.update`; previous config kept. |
| `stop_flush_timeout` | `false` | none | `session.stop` flush did not finish within `FS_REALTIME_STOP_FLUSH_TIMEOUT_S`. |
| `engine_timeout` | `false` | none | Bounded wait on `open_session`, `health`, `push_audio`, `skip_audio`, or `update_config` expired. |
| `engine_error` | `false` | none | Engine raised an unhandled error or emitted a non-recoverable `session.error`. |

### `session.closed`

Final event before the server closes the WebSocket.

```json
{
  "type": "session.closed",
  "event_id": "evt_7",
  "session_id": "rt_0123456789ab",
  "reason": "client_stop",
  "audio_bytes": 32768,
  "audio_ms": 1024,
  "dropped_frames": 0,
  "dropped_bytes": 0,
  "dropped_ms": 0
}
```

#### Close reasons and WebSocket close codes

| `reason` | Close code | Trigger |
|---|---|---|
| `client_stop` | `1000` | Clean `session.stop` (before or after `session.update`). |
| `invalid_audio_format` | `1003` | Container header detected on first non-empty binary audio frame. |
| `init_timeout` | `1008` | Initial `session.update` not received in time. |
| `engine_not_configured` | `1011` | Realtime engine not configured. |
| `engine_error` | `1011` | Engine raised an exception or emitted a non-recoverable `session.error`. |
| `engine_timeout` | `1011` | Bounded engine operation timed out. |
| `engine_not_ready` | `1013` | Engine not warmed up. |
| `capacity_exceeded` | `1013` | `FS_REALTIME_MAX_SESSIONS` limit reached. |
| `backpressure_overflow` | `1013` | Audio queue overflow under policy `close`. |
| `stop_flush_timeout` | `1013` | Flush on `session.stop` exceeded `FS_REALTIME_STOP_FLUSH_TIMEOUT_S`. |
| `server_shutdown` | `1012` (server) / `none` (cancelled) | Server shutdown closed or cancelled the session (handler cancellation logged with `outcome: "cancelled"`, `status_code: 499`, `ws_close_code: null`). |
| `client_disconnect` | `none` | Client closed or dropped the socket (logged with `outcome: "cancelled"`, `status_code: 499`, `ws_close_code: null`; no `session.closed` can be sent). |
