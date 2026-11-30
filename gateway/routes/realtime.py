"""Live speech WebSocket interface: GET /v1/realtime/transcription.

Protocol summary (see docs/live-protocol.md for event schemas, error codes, and examples):
- Client sends JSON ``session.update`` (16 kHz mono 16-bit PCM, candidate languages,
  custom word list, ``diarization`` flag, optional ``second_pass`` refinement), then
  binary PCM frames. Client may send ``session.update`` mid-session to change
  languages or custom word list, and ``session.stop`` to flush cleanly.
- Server sends JSON events: ``session.ready``, ``transcript.partial``,
  ``transcript.final``, ``transcript.revised``, ``speaker.updated``,
  ``session.error``, ``session.closed``.
- Enforces max parallel sessions, bounded per-session audio queue with configurable
  back-pressure policy (``drop_oldest`` or ``close``), bounded engine waits
  interruptible by client disconnect, clean stop flush without evicting queued frames,
  and immediate slot release and cleanup on disconnect or error.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Iterable
from typing import Any, TypeVar

import anyio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from gateway.auth import check_websocket_auth
from gateway.config import Settings
from gateway.engines.base import RealtimeSession, RealtimeSessionConfig, RealtimeTranscriptionEngine
from gateway.errors import EngineNotReadyError
from gateway.logging import CallLogger
from gateway.runtime import EngineRegistry, _await_bounded, cancel_tasks_bounded

router = APIRouter()
_logger = logging.getLogger("fireside.realtime")

T = TypeVar("T")


class _WaitTimeoutError(Exception):
    """Internal sentinel distinguishing a helper wait timeout from an engine TimeoutError."""


class _FatalEngineEventError(Exception):
    """Raised by the sender task after forwarding a non-recoverable engine session.error."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code

_MAX_CANDIDATE_LANGUAGES = 10
_MAX_PHRASE_LIST = 500
_ALLOWED_SESSION_KEYS: frozenset[str] = frozenset(
    {
        "sample_rate",
        "channels",
        "encoding",
        "candidate_languages",
        "phrase_list",
        "diarization",
        "second_pass",
    }
)
_ALLOWED_ENGINE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "transcript.partial",
        "transcript.final",
        "transcript.revised",
        "speaker.updated",
        "session.error",
    }
)
_CONTAINER_MAGICS: tuple[tuple[bytes, str], ...] = (
    (b"RIFF", "WAV"),
    (b"OggS", "OGG"),
    (b"\x1a\x45\xdf\xa3", "WebM/Matroska"),
    (b"ID3", "MP3"),
    (b"fLaC", "FLAC"),
)


class RealtimeSessionManager:
    """Tracks active parallel live speech sessions against the configured cap.

    Both ``acquire`` and ``release`` are synchronous (no await points) so slot
    updates are atomic on the event loop and cannot be skipped by cancellation.
    """

    def __init__(self, max_sessions: int) -> None:
        self._max_sessions = max_sessions
        self._active = 0

    @property
    def active_count(self) -> int:
        return self._active

    def acquire(self) -> bool:
        if self._active >= self._max_sessions:
            return False
        self._active += 1
        return True

    def release(self) -> None:
        self._active = max(0, self._active - 1)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_session_config(
    raw: dict[str, Any],
    *,
    existing: RealtimeSessionConfig | None = None,
) -> tuple[RealtimeSessionConfig | None, str | None]:
    if "session" in raw:
        session_obj = raw["session"]
        if not isinstance(session_obj, dict):
            return None, "Field 'session' must be a JSON object."
        extra_top = sorted(set(raw.keys()) - {"type", "session"})
        if extra_top:
            return None, f"Unsupported top-level field(s) in session.update: {', '.join(extra_top)}."
        cfg_dict = session_obj
    else:
        cfg_dict = {k: v for k, v in raw.items() if k != "type"}

    unknown_keys = sorted(set(cfg_dict.keys()) - _ALLOWED_SESSION_KEYS)
    if unknown_keys:
        return None, f"Unsupported session config field(s): {', '.join(unknown_keys)}."

    if existing is None:
        sample_rate = cfg_dict.get("sample_rate", 16000)
        channels = cfg_dict.get("channels", 1)
        encoding = cfg_dict.get("encoding", "pcm_s16le")
        if not _is_strict_int(sample_rate) or sample_rate != 16000:
            return None, "sample_rate must be the integer 16000 Hz."
        if not _is_strict_int(channels) or channels != 1:
            return None, "channels must be the integer 1 (mono)."
        if encoding != "pcm_s16le":
            return None, "encoding must be 'pcm_s16le' (16-bit signed little-endian PCM)."

        diarization = cfg_dict.get("diarization", True)
        if not isinstance(diarization, bool):
            return None, "diarization must be a boolean."
        second_pass = cfg_dict.get("second_pass", False)
        if not isinstance(second_pass, bool):
            return None, "second_pass must be a boolean."
    else:
        for locked_key, locked_val in (
            ("sample_rate", existing.sample_rate),
            ("channels", existing.channels),
            ("encoding", existing.encoding),
            ("diarization", existing.diarization),
            ("second_pass", existing.second_pass),
        ):
            if locked_key in cfg_dict:
                val = cfg_dict[locked_key]
                if (locked_key in ("sample_rate", "channels") and not _is_strict_int(val)) or val != locked_val:
                    return None, f"Field '{locked_key}' cannot be changed mid-session."
        sample_rate = existing.sample_rate
        channels = existing.channels
        encoding = existing.encoding
        diarization = existing.diarization
        second_pass = existing.second_pass

    cand_langs = cfg_dict.get(
        "candidate_languages",
        list(existing.candidate_languages) if existing is not None else [],
    )
    if not isinstance(cand_langs, list) or not all(isinstance(x, str) and x.strip() for x in cand_langs):
        return None, "candidate_languages must be a list of non-empty language code strings."
    if len(cand_langs) > _MAX_CANDIDATE_LANGUAGES:
        return None, f"candidate_languages may contain at most {_MAX_CANDIDATE_LANGUAGES} items."

    phrase_list = cfg_dict.get(
        "phrase_list",
        list(existing.phrase_list) if existing is not None else [],
    )
    if not isinstance(phrase_list, list) or not all(isinstance(x, str) and x.strip() for x in phrase_list):
        return None, "phrase_list must be a list of non-empty strings."
    if len(phrase_list) > _MAX_PHRASE_LIST:
        return None, f"phrase_list may contain at most {_MAX_PHRASE_LIST} items."

    return (
        RealtimeSessionConfig(
            sample_rate=sample_rate,
            channels=channels,
            encoding=encoding,
            candidate_languages=[x.strip() for x in cand_langs],
            phrase_list=[x.strip() for x in phrase_list],
            diarization=diarization,
            second_pass=second_pass,
        ),
        None,
    )


def _detect_container_magic(frame: bytes) -> str | None:
    for magic, label in _CONTAINER_MAGICS:
        if frame.startswith(magic):
            return label
    if len(frame) >= 8 and frame[4:8] == b"ftyp":
        return "MP4/M4A"
    return None


@router.websocket("/v1/realtime/transcription")
async def realtime_transcription(websocket: WebSocket) -> None:
    settings: Settings = websocket.app.state.settings
    registry: EngineRegistry = websocket.app.state.registry
    call_logger: CallLogger = websocket.app.state.call_logger
    manager: RealtimeSessionManager = websocket.app.state.realtime_sessions
    t0 = time.monotonic()

    if not check_websocket_auth(websocket):
        try:
            await websocket.close(code=1008, reason="unauthorized")
        except WebSocketDisconnect:
            pass
        finally:
            call_logger.record(
                job="realtime_transcription",
                engine=registry.engine_label("realtime_transcription"),
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome="unauthorized",
                status_code=403,
                ws_close_code=1008,
                error_code="unauthorized",
            )
        return

    session_id = f"rt_{uuid.uuid4().hex[:12]}"
    send_lock = asyncio.Lock()
    event_seq = 0

    async def send_event(event_type: str, fields: dict[str, Any]) -> None:
        nonlocal event_seq
        async with send_lock:
            event_seq += 1
            # Place gateway envelope keys last so engine payloads can never overwrite them.
            payload = {
                **fields,
                "type": event_type,
                "event_id": f"evt_{event_seq}",
                "session_id": session_id,
            }
            await websocket.send_json(payload)

    slot = registry.slot("realtime_transcription")
    if slot.engine is None:
        try:
            await websocket.accept()
            await send_event(
                "session.error",
                {
                    "error": {
                        "code": "engine_not_configured",
                        "message": "No engine is configured for 'realtime_transcription'.",
                        "recoverable": False,
                    }
                },
            )
            await send_event(
                "session.closed",
                {
                    "reason": "engine_not_configured",
                    "audio_bytes": 0,
                    "audio_ms": 0,
                    "dropped_frames": 0,
                    "dropped_bytes": 0,
                    "dropped_ms": 0,
                },
            )
            await websocket.close(code=1011, reason="engine not configured")
        except WebSocketDisconnect:
            pass
        finally:
            call_logger.record(
                job="realtime_transcription",
                engine="not configured",
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome="not_implemented",
                status_code=501,
                ws_close_code=1011,
                error_code="engine_not_configured",
            )
        return

    engine: RealtimeTranscriptionEngine = slot.engine  # type: ignore[assignment]
    if not slot.warmed:
        public_detail = "initial warm-up failed; check /status or server logs" if slot.warm_error else None
        not_ready_msg = EngineNotReadyError(
            "realtime_transcription",
            settings.retry_after_s,
            detail=public_detail,
            auto_retry=registry.rewarm_enabled,
        ).message
        try:
            await websocket.accept()
            await send_event(
                "session.error",
                {
                    "error": {
                        "code": "engine_not_ready",
                        "message": not_ready_msg,
                        "retry_after_s": settings.retry_after_s,
                        "recoverable": False,
                    }
                },
            )
            await send_event(
                "session.closed",
                {
                    "reason": "engine_not_ready",
                    "audio_bytes": 0,
                    "audio_ms": 0,
                    "dropped_frames": 0,
                    "dropped_bytes": 0,
                    "dropped_ms": 0,
                },
            )
            await websocket.close(code=1013, reason="engine not ready")
        except WebSocketDisconnect:
            pass
        finally:
            call_logger.record(
                job="realtime_transcription",
                engine=engine.engine_label,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome="not_ready",
                status_code=503,
                ws_close_code=1013,
                error_code="engine_not_ready",
            )
        return

    acquired = manager.acquire()
    if not acquired:
        try:
            await websocket.accept()
            await send_event(
                "session.error",
                {
                    "error": {
                        "code": "max_sessions_exceeded",
                        "message": f"Maximum parallel live sessions ({settings.realtime_max_sessions}) reached.",
                        "retry_after_s": settings.retry_after_s,
                        "recoverable": False,
                    }
                },
            )
            await send_event(
                "session.closed",
                {
                    "reason": "capacity_exceeded",
                    "audio_bytes": 0,
                    "audio_ms": 0,
                    "dropped_frames": 0,
                    "dropped_bytes": 0,
                    "dropped_ms": 0,
                },
            )
            await websocket.close(code=1013, reason="max parallel sessions exceeded")
        except WebSocketDisconnect:
            pass
        finally:
            call_logger.record(
                job="realtime_transcription",
                engine=engine.engine_label,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome="rejected",
                status_code=429,
                ws_close_code=1013,
                error_code="max_sessions_exceeded",
            )
        return

    session: RealtimeSession | None = None
    audio_bytes = 0
    dropped_frames = 0
    dropped_bytes = 0
    close_reason = "client_disconnect"
    close_code: int | None = None
    outcome = "ok"
    http_status = 200
    error_code: str | None = None
    feeder_task: asyncio.Task[None] | None = None
    sender_task: asyncio.Task[None] | None = None
    prefetched: deque[dict[str, Any]] = deque()
    prefetched_cap = max(settings.realtime_max_queue_frames, 1)
    client_disconnected = False
    engine_wait_timeout_s = settings.health_probe_timeout_s

    async def _close_session_bounded(target: RealtimeSession) -> None:
        try:
            with anyio.CancelScope(shield=True):
                await _await_bounded(target.close(), timeout_s=min(2.0, settings.health_probe_timeout_s))
        except BaseException:
            pass

    async def _await_or_disconnect(
        coro: Awaitable[T],
        *,
        timeout_s: float,
        buffer_messages: bool = True,
        watch_tasks: Iterable[asyncio.Task[Any]] = (),
    ) -> T:
        """Await an engine/queue operation with a hard timeout while still noticing disconnect."""
        nonlocal client_disconnected
        if timeout_s <= 0:
            close_fn = getattr(coro, "close", None)
            if callable(close_fn):
                close_fn()
            raise _WaitTimeoutError()

        async def _wrap() -> T:
            return await coro

        work_task: asyncio.Task[T] = asyncio.create_task(_wrap())
        watched = [t for t in watch_tasks if t is not None]
        deadline_at = time.monotonic() + timeout_s
        recv_task: asyncio.Task[dict[str, Any]] | None = None
        returned_ok = False
        try:
            while True:
                for bg in watched:
                    if bg.done():
                        if not bg.cancelled():
                            bg_exc = bg.exception()
                            if bg_exc is not None:
                                raise bg_exc
                        raise RuntimeError("Realtime engine session terminated unexpectedly.")

                rem = deadline_at - time.monotonic()
                if rem <= 0:
                    raise _WaitTimeoutError()

                can_recv = (not client_disconnected) and (not buffer_messages or len(prefetched) < prefetched_cap)
                if can_recv and recv_task is None:
                    recv_task = asyncio.create_task(websocket.receive())

                wait_set: set[asyncio.Task[Any]] = {work_task, *watched}
                if recv_task is not None:
                    wait_set.add(recv_task)

                done, _ = await asyncio.wait(
                    wait_set,
                    timeout=rem,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    raise _WaitTimeoutError()

                for bg in watched:
                    if bg in done and work_task not in done:
                        if not bg.cancelled():
                            bg_exc = bg.exception()
                            if bg_exc is not None:
                                raise bg_exc
                        raise RuntimeError("Realtime engine session terminated unexpectedly.")

                # Preserve any message or disconnect received in the same wait as work_task.
                disconnect_msg: dict[str, Any] | None = None
                if recv_task is not None and recv_task in done:
                    msg = recv_task.result()
                    recv_task = None
                    if msg.get("type") == "websocket.disconnect":
                        client_disconnected = True
                        disconnect_msg = msg
                    elif buffer_messages:
                        prefetched.append(msg)

                if work_task in done:
                    if recv_task is not None:
                        await cancel_tasks_bounded([recv_task], timeout_s=0.1)
                        if recv_task.done() and not recv_task.cancelled() and recv_task.exception() is None:
                            late_msg = recv_task.result()
                            if late_msg.get("type") == "websocket.disconnect":
                                client_disconnected = True
                                disconnect_msg = late_msg
                            elif buffer_messages:
                                prefetched.append(late_msg)
                        recv_task = None
                    if disconnect_msg is not None:
                        raise WebSocketDisconnect(code=int(disconnect_msg.get("code") or 1000))
                    returned_ok = True
                    return work_task.result()

                if disconnect_msg is not None:
                    raise WebSocketDisconnect(code=int(disconnect_msg.get("code") or 1000))
        finally:
            to_cancel = [t for t in (work_task, recv_task) if t is not None and not t.done()]
            if to_cancel:
                await cancel_tasks_bounded(to_cancel, timeout_s=0.5)
            if not returned_ok and work_task.done() and not work_task.cancelled() and work_task.exception() is None:
                late_res = work_task.result()
                if isinstance(late_res, RealtimeSession):
                    await _close_session_bounded(late_res)

    async def _next_message(timeout_s: float | None = None) -> dict[str, Any]:
        if prefetched:
            return prefetched.popleft()
        if client_disconnected:
            return {"type": "websocket.disconnect", "code": 1000}
        if timeout_s is None:
            return await websocket.receive()
        if timeout_s <= 0:
            raise _WaitTimeoutError()
        recv_task = asyncio.create_task(websocket.receive())
        try:
            done, _ = await asyncio.wait({recv_task}, timeout=timeout_s)
            if recv_task in done:
                return recv_task.result()
            await cancel_tasks_bounded([recv_task], timeout_s=0.1)
            raise _WaitTimeoutError()
        except asyncio.CancelledError:
            if not recv_task.done():
                recv_task.cancel()
            raise

    try:
        await websocket.accept()

        # Step 1: wait for initial session.update within realtime_init_timeout_s.
        config: RealtimeSessionConfig | None = None
        init_deadline = time.monotonic() + settings.realtime_init_timeout_s
        while config is None:
            rem_init = init_deadline - time.monotonic()
            try:
                msg = await _next_message(timeout_s=rem_init)
            except (_WaitTimeoutError, asyncio.TimeoutError):
                outcome = "timeout"
                http_status = 504
                close_reason = "init_timeout"
                close_code = 1008
                error_code = "init_timeout"
                await send_event(
                    "session.error",
                    {
                        "error": {
                            "code": "init_timeout",
                            "message": f"Initial 'session.update' was not received within {settings.realtime_init_timeout_s:.1f}s.",
                            "recoverable": False,
                        }
                    },
                )
                await send_event(
                    "session.closed",
                    {
                        "reason": close_reason,
                        "audio_bytes": 0,
                        "audio_ms": 0,
                        "dropped_frames": 0,
                        "dropped_bytes": 0,
                        "dropped_ms": 0,
                    },
                )
                await websocket.close(code=close_code, reason="init timeout")
                return

            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                client_disconnected = True
                outcome = "cancelled"
                http_status = 499
                close_reason = "client_disconnect"
                close_code = None
                error_code = "client_disconnected"
                return
            if msg.get("bytes") is not None:
                await send_event(
                    "session.error",
                    {
                        "error": {
                            "code": "session_not_initialized",
                            "message": "Send a JSON 'session.update' message before streaming binary PCM frames.",
                            "recoverable": True,
                        }
                    },
                )
                continue
            text_data = msg.get("text")
            if text_data is None:
                continue
            try:
                text_data.encode("utf-8")
                parsed = json.loads(text_data)
            except (ValueError, RecursionError, UnicodeEncodeError):
                await send_event(
                    "session.error",
                    {"error": {"code": "invalid_json", "message": "Control message must be valid JSON.", "recoverable": True}},
                )
                continue
            if not isinstance(parsed, dict):
                await send_event(
                    "session.error",
                    {"error": {"code": "invalid_message", "message": "Control message must be a JSON object.", "recoverable": True}},
                )
                continue
            if parsed.get("type") != "session.update":
                if parsed.get("type") == "session.stop":
                    close_reason = "client_stop"
                    close_code = 1000
                    await send_event(
                        "session.closed",
                        {
                            "reason": close_reason,
                            "audio_bytes": 0,
                            "audio_ms": 0,
                            "dropped_frames": 0,
                            "dropped_bytes": 0,
                            "dropped_ms": 0,
                        },
                    )
                    await websocket.close(code=1000)
                    return
                await send_event(
                    "session.error",
                    {
                        "error": {
                            "code": "session_not_initialized",
                            "message": "First message must have type 'session.update'.",
                            "recoverable": True,
                        }
                    },
                )
                continue

            validated_cfg, cfg_err = _validate_session_config(parsed)
            if cfg_err is not None or validated_cfg is None:
                await send_event(
                    "session.error",
                    {"error": {"code": "invalid_session_config", "message": cfg_err or "Invalid config.", "recoverable": True}},
                )
                continue
            config = validated_cfg

        session = await _await_or_disconnect(
            engine.open_session(config),
            timeout_s=engine_wait_timeout_s,
            buffer_messages=True,
        )
        probe = registry.slot("realtime_transcription").last_probe
        model_name = probe.model if probe is not None else None
        if model_name is None:
            h = await _await_or_disconnect(
                engine.health(timeout_s=settings.health_probe_timeout_s),
                timeout_s=settings.health_probe_timeout_s,
                buffer_messages=True,
            )
            model_name = h.model

        def _session_payload(cfg: RealtimeSessionConfig) -> dict[str, Any]:
            return {
                "sample_rate": cfg.sample_rate,
                "channels": cfg.channels,
                "encoding": cfg.encoding,
                "candidate_languages": list(cfg.candidate_languages),
                "phrase_list": list(cfg.phrase_list),
                "diarization": cfg.diarization,
                "second_pass": cfg.second_pass,
            }

        await send_event(
            "session.ready",
            {
                "session": _session_payload(config),
                "model": model_name,
                "limits": registry.limits_for("realtime_transcription"),
            },
        )

        audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=settings.realtime_max_queue_frames)
        seen_first_audio = False
        pending_gap_bytes = 0
        last_bp_error_at = -1.0
        finalized_utterances: set[str] = set()

        async def _feeder() -> None:
            nonlocal pending_gap_bytes
            assert session is not None
            while True:
                item = await audio_queue.get()
                try:
                    if pending_gap_bytes > 0:
                        gap = pending_gap_bytes
                        pending_gap_bytes = 0
                        await _await_bounded(session.skip_audio(gap), timeout_s=engine_wait_timeout_s)
                    if item is None:
                        await session.finish()
                        return
                    await _await_bounded(session.push_audio(item), timeout_s=engine_wait_timeout_s)
                finally:
                    audio_queue.task_done()

        async def _sender() -> None:
            assert session is not None
            async for evt in session.events():
                if evt.type not in _ALLOWED_ENGINE_EVENT_TYPES:
                    _logger.warning("Dropping unexpected realtime engine event type: %r", evt.type)
                    continue
                payload = dict(evt.payload) if isinstance(evt.payload, dict) else {}
                if evt.type == "transcript.final":
                    uid = payload.get("utterance_id")
                    if isinstance(uid, str) and uid:
                        finalized_utterances.add(uid)
                elif evt.type == "transcript.revised":
                    uid = payload.get("utterance_id")
                    if not isinstance(uid, str) or uid not in finalized_utterances:
                        _logger.warning("Dropping transcript.revised referencing unknown utterance_id.")
                        continue
                elif evt.type == "speaker.updated":
                    uids = payload.get("utterance_ids")
                    if isinstance(uids, list):
                        known_uids = [u for u in uids if isinstance(u, str) and u in finalized_utterances]
                        if not known_uids:
                            _logger.warning("Dropping speaker.updated referencing no known utterance_ids.")
                            continue
                        payload["utterance_ids"] = known_uids
                await send_event(evt.type, payload)
                if evt.type == "session.error":
                    err_obj = payload.get("error")
                    if isinstance(err_obj, dict) and err_obj.get("recoverable") is False:
                        raise _FatalEngineEventError(str(err_obj.get("code") or "engine_error"))

        feeder_task = asyncio.create_task(_feeder(), name=f"rt-feeder-{session_id}")
        sender_task = asyncio.create_task(_sender(), name=f"rt-sender-{session_id}")

        # Step 2: receive binary PCM frames and mid-session control messages while supervising engine tasks.
        while True:
            if feeder_task.done() or sender_task.done():
                for bg_task in (feeder_task, sender_task):
                    if bg_task.done() and not bg_task.cancelled():
                        bg_exc = bg_task.exception()
                        if bg_exc is not None:
                            raise bg_exc
                raise RuntimeError("Realtime engine session terminated unexpectedly.")

            from_prefetched = False
            if prefetched:
                msg = prefetched.popleft()
                from_prefetched = True
            elif client_disconnected:
                msg = {"type": "websocket.disconnect", "code": 1000}
            else:
                recv_task = asyncio.create_task(websocket.receive())
                try:
                    done, _ = await asyncio.wait(
                        {recv_task, feeder_task, sender_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if recv_task not in done:
                        await cancel_tasks_bounded([recv_task], timeout_s=0.1)
                        for bg_task in (feeder_task, sender_task):
                            if bg_task.done() and not bg_task.cancelled():
                                bg_exc = bg_task.exception()
                                if bg_exc is not None:
                                    raise bg_exc
                        raise RuntimeError("Realtime engine session terminated unexpectedly.")
                    msg = recv_task.result()
                except asyncio.CancelledError:
                    if not recv_task.done():
                        recv_task.cancel()
                    raise

            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                client_disconnected = True
                outcome = "cancelled"
                http_status = 499
                close_reason = "client_disconnect"
                close_code = None
                error_code = "client_disconnected"
                return

            if msg.get("bytes") is not None:
                frame: bytes = msg["bytes"]
                if not frame:
                    continue
                if not seen_first_audio:
                    container = _detect_container_magic(frame)
                    if container is not None:
                        outcome = "rejected"
                        http_status = 400
                        close_reason = "invalid_audio_format"
                        close_code = 1003
                        error_code = "invalid_audio_format"
                        await send_event(
                            "session.error",
                            {
                                "error": {
                                    "code": "invalid_audio_format",
                                    "message": f"Container format {container} is not accepted; send headerless 16 kHz mono 16-bit PCM.",
                                    "recoverable": False,
                                }
                            },
                        )
                        await cancel_tasks_bounded([feeder_task, sender_task], timeout_s=0.5)
                        break
                if len(frame) > settings.realtime_max_frame_bytes:
                    await send_event(
                        "session.error",
                        {
                            "error": {
                                "code": "frame_too_large",
                                "message": f"Audio frame ({len(frame)} bytes) exceeds max_frame_bytes ({settings.realtime_max_frame_bytes}).",
                                "recoverable": True,
                            }
                        },
                    )
                    continue
                if len(frame) % 2 != 0:
                    await send_event(
                        "session.error",
                        {
                            "error": {
                                "code": "invalid_audio_format",
                                "message": "16-bit PCM frame byte length must be even.",
                                "recoverable": True,
                            }
                        },
                    )
                    continue
                seen_first_audio = True

                if audio_queue.full():
                    if settings.realtime_backpressure_policy == "close":
                        dropped_frames += 1
                        dropped_bytes += len(frame)
                        close_reason = "backpressure_overflow"
                        close_code = 1013
                        outcome = "error"
                        http_status = 503
                        error_code = "backpressure_overflow"
                        await send_event(
                            "session.error",
                            {
                                "error": {
                                    "code": "backpressure_overflow",
                                    "message": "Audio queue capacity exceeded; closing session per backpressure policy 'close'.",
                                    "recoverable": False,
                                    "dropped_frames": dropped_frames,
                                    "dropped_bytes": dropped_bytes,
                                    "dropped_ms": dropped_bytes // 32,
                                }
                            },
                        )
                        await cancel_tasks_bounded([feeder_task, sender_task], timeout_s=0.5)
                        break

                    # Policy "drop_oldest": evict oldest queued frame to keep latency bounded.
                    evicted_len = 0
                    try:
                        evicted = audio_queue.get_nowait()
                        audio_queue.task_done()
                        if evicted is not None:
                            evicted_len = len(evicted)
                    except asyncio.QueueEmpty:
                        pass
                    dropped_frames += 1
                    dropped_bytes += evicted_len
                    pending_gap_bytes += evicted_len
                    audio_queue.put_nowait(frame)
                    audio_bytes += len(frame)

                    now_bp = time.monotonic()
                    if last_bp_error_at < 0 or (now_bp - last_bp_error_at) >= 0.5:
                        last_bp_error_at = now_bp
                        await send_event(
                            "session.error",
                            {
                                "error": {
                                    "code": "backpressure_dropped",
                                    "message": "Audio input exceeded bounded queue; oldest queued frame was dropped.",
                                    "recoverable": True,
                                    "dropped_frames": dropped_frames,
                                    "dropped_bytes": dropped_bytes,
                                    "dropped_ms": dropped_bytes // 32,
                                }
                            },
                        )
                else:
                    audio_queue.put_nowait(frame)
                    audio_bytes += len(frame)
                if from_prefetched:
                    # Yield so the feeder task can drain queued frames instead of filling the queue synchronously.
                    await asyncio.sleep(0)
                continue

            text_data = msg.get("text")
            if text_data is None:
                continue
            try:
                text_data.encode("utf-8")
                parsed = json.loads(text_data)
            except (ValueError, RecursionError, UnicodeEncodeError):
                await send_event(
                    "session.error",
                    {"error": {"code": "invalid_json", "message": "Control message must be valid JSON.", "recoverable": True}},
                )
                continue
            if not isinstance(parsed, dict):
                await send_event(
                    "session.error",
                    {"error": {"code": "invalid_message", "message": "Control message must be a JSON object.", "recoverable": True}},
                )
                continue

            ctrl_type = parsed.get("type")
            if ctrl_type == "session.update":
                updated_cfg, cfg_err = _validate_session_config(parsed, existing=config)
                if cfg_err is not None or updated_cfg is None:
                    await send_event(
                        "session.error",
                        {"error": {"code": "invalid_session_config", "message": cfg_err or "Invalid update.", "recoverable": True}},
                    )
                    continue
                # Drain already-queued audio frames before applying the new configuration.
                try:
                    await _await_or_disconnect(
                        audio_queue.join(),
                        timeout_s=settings.realtime_stop_flush_timeout_s,
                        buffer_messages=True,
                        watch_tasks=(feeder_task, sender_task),
                    )
                except _WaitTimeoutError:
                    await send_event(
                        "session.error",
                        {
                            "error": {
                                "code": "update_drain_timeout",
                                "message": (
                                    f"Queued audio did not drain within {settings.realtime_stop_flush_timeout_s:.1f}s; "
                                    "session configuration was not updated."
                                ),
                                "recoverable": True,
                            }
                        },
                    )
                    continue

                await _await_or_disconnect(
                    session.update_config(
                        candidate_languages=updated_cfg.candidate_languages,
                        phrase_list=updated_cfg.phrase_list,
                    ),
                    timeout_s=engine_wait_timeout_s,
                    buffer_messages=True,
                )
                config = updated_cfg
                await send_event(
                    "session.ready",
                    {
                        "updated": True,
                        "session": _session_payload(config),
                        "model": model_name,
                        "limits": registry.limits_for("realtime_transcription"),
                    },
                )
            elif ctrl_type == "session.stop":
                close_reason = "client_stop"
                close_code = 1000
                flush_deadline = time.monotonic() + settings.realtime_stop_flush_timeout_s
                try:
                    # Wait for queue capacity instead of silently evicting a queued frame on clean stop.
                    await _await_or_disconnect(
                        audio_queue.put(None),
                        timeout_s=flush_deadline - time.monotonic(),
                        buffer_messages=False,
                        watch_tasks=(feeder_task, sender_task),
                    )
                    await _await_or_disconnect(
                        asyncio.gather(feeder_task, sender_task),
                        timeout_s=flush_deadline - time.monotonic(),
                        buffer_messages=False,
                    )
                except _WaitTimeoutError:
                    outcome = "timeout"
                    http_status = 504
                    close_reason = "stop_flush_timeout"
                    close_code = 1013
                    error_code = "stop_flush_timeout"
                    await cancel_tasks_bounded([feeder_task, sender_task], timeout_s=0.5)
                    await send_event(
                        "session.error",
                        {
                            "error": {
                                "code": "stop_flush_timeout",
                                "message": f"Flush did not complete within {settings.realtime_stop_flush_timeout_s:.1f}s.",
                                "recoverable": False,
                            }
                        },
                    )
                break
            else:
                await send_event(
                    "session.error",
                    {
                        "error": {
                            "code": "unsupported_message",
                            "message": f"Unsupported message type {ctrl_type!r}.",
                            "recoverable": True,
                        }
                    },
                )

        # Send clean session.closed and close socket.
        await send_event(
            "session.closed",
            {
                "reason": close_reason,
                "audio_bytes": audio_bytes,
                "audio_ms": audio_bytes // 32,
                "dropped_frames": dropped_frames,
                "dropped_bytes": dropped_bytes,
                "dropped_ms": dropped_bytes // 32,
            },
        )
        await websocket.close(code=close_code if close_code is not None else 1000)
    except WebSocketDisconnect:
        outcome = "cancelled"
        http_status = 499
        close_reason = "client_disconnect"
        close_code = None
        error_code = "client_disconnected"
    except asyncio.CancelledError:
        outcome = "cancelled"
        http_status = 499
        close_reason = "server_shutdown"
        close_code = None
        error_code = "cancelled"
        raise
    except _FatalEngineEventError as exc:
        outcome = "error"
        http_status = 500
        close_reason = "engine_error"
        close_code = 1011
        error_code = exc.code
        await cancel_tasks_bounded([t for t in (feeder_task, sender_task) if t is not None], timeout_s=0.5)
        try:
            await send_event(
                "session.closed",
                {
                    "reason": close_reason,
                    "audio_bytes": audio_bytes,
                    "audio_ms": audio_bytes // 32,
                    "dropped_frames": dropped_frames,
                    "dropped_bytes": dropped_bytes,
                    "dropped_ms": dropped_bytes // 32,
                },
            )
            await websocket.close(code=close_code, reason="engine error")
        except Exception:
            pass
    except (_WaitTimeoutError, asyncio.TimeoutError):
        outcome = "timeout"
        http_status = 504
        close_reason = "engine_timeout"
        close_code = 1011
        error_code = "engine_timeout"
        await cancel_tasks_bounded([t for t in (feeder_task, sender_task) if t is not None], timeout_s=0.5)
        try:
            await send_event(
                "session.error",
                {
                    "error": {
                        "code": "engine_timeout",
                        "message": "Live transcription engine operation timed out.",
                        "recoverable": False,
                    }
                },
            )
            await send_event(
                "session.closed",
                {
                    "reason": close_reason,
                    "audio_bytes": audio_bytes,
                    "audio_ms": audio_bytes // 32,
                    "dropped_frames": dropped_frames,
                    "dropped_bytes": dropped_bytes,
                    "dropped_ms": dropped_bytes // 32,
                },
            )
            await websocket.close(code=close_code, reason="engine timeout")
        except Exception:
            pass
    except Exception as exc:
        outcome = "error"
        http_status = 500
        close_reason = "engine_error"
        close_code = 1011
        error_code = "engine_error"
        _logger.warning("Realtime transcription session failed: %s", type(exc).__name__)
        await cancel_tasks_bounded([t for t in (feeder_task, sender_task) if t is not None], timeout_s=0.5)
        try:
            await send_event(
                "session.error",
                {
                    "error": {
                        "code": "engine_error",
                        "message": f"Live transcription engine failed ({type(exc).__name__}).",
                        "recoverable": False,
                    }
                },
            )
            await send_event(
                "session.closed",
                {
                    "reason": close_reason,
                    "audio_bytes": audio_bytes,
                    "audio_ms": audio_bytes // 32,
                    "dropped_frames": dropped_frames,
                    "dropped_bytes": dropped_bytes,
                    "dropped_ms": dropped_bytes // 32,
                },
            )
            await websocket.close(code=close_code, reason="engine error")
        except Exception:
            pass
    finally:
        # Release slot, trigger task cancellation, and log synchronously BEFORE any await so
        # cancellation during cleanup can never leak a session slot or drop the call-log entry.
        if acquired:
            manager.release()
            acquired = False
        active_tasks = [t for t in (feeder_task, sender_task) if t is not None]
        for task in active_tasks:
            if not task.done():
                task.cancel()
        call_logger.record(
            job="realtime_transcription",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=http_status,
            ws_close_code=close_code,
            sizes={
                "audio_bytes": audio_bytes,
                "audio_ms": audio_bytes // 32,
                "dropped_frames": dropped_frames,
                "dropped_bytes": dropped_bytes,
            },
            error_code=error_code,
        )
        if active_tasks:
            try:
                await cancel_tasks_bounded(active_tasks, timeout_s=0.5)
            except asyncio.CancelledError:
                pass
        if session is not None:
            await _close_session_bounded(session)
