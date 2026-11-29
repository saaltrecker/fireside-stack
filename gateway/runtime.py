"""Engine registry, warm-up lifecycle, health probing, request helpers, and bounded deadline execution.

No model is loaded or downloaded inside a request. Every configured engine must
pass ``warm()`` at startup or via ``POST /admin/warm`` before serving traffic.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TypeVar

import anyio
from fastapi import Request

from gateway.config import ALL_JOBS, Settings
from gateway.engines.base import BaseEngine, EngineHealth
from gateway.engines.chat_upstream import OpenAICompatibleChatEngine
from gateway.engines.fakes import (
    FakeChatEngine,
    FakeEmbeddingEngine,
    FakeImageEngine,
    FakePIIEngine,
    FakeRealtimeTranscriptionEngine,
    FakeTranscriptionEngine,
    FakeTranslationEngine,
)
from gateway.errors import (
    ClientDisconnectedError,
    DeadlineExceededError,
    EngineNotConfiguredError,
    EngineNotReadyError,
    InvalidRequestError,
    PayloadTooLargeError,
)

T = TypeVar("T")

_startup_logger = logging.getLogger("fireside.startup")

# Default JSON request body limit (4 MiB) so oversized JSON payloads are rejected before json.loads().
DEFAULT_MAX_JSON_BODY_BYTES = 4 * 1024 * 1024


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def mark_call_logged(request: Request | None) -> None:
    """Record on ``request.state`` that the route handler wrote the call-log entry."""
    if request is not None:
        request.state._call_logged = True


def validate_model_name(raw: Any, *, style: str = "openai") -> str:
    """Validate an optional client ``model`` string so it is safe for response headers."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise InvalidRequestError("Field 'model' must be a string.", style=style)
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if len(cleaned) > 256 or not all(0x20 <= ord(ch) <= 0x7E for ch in cleaned):
        raise InvalidRequestError(
            "Field 'model' must be a printable ASCII string of at most 256 characters.",
            code="invalid_model_name",
            style=style,
        )
    return cleaned


async def read_json_body(
    request: Request,
    *,
    max_bytes: int = DEFAULT_MAX_JSON_BODY_BYTES,
    style: str = "openai",
    allow_empty: bool = False,
) -> Any:
    """Read and parse a JSON body with a hard byte limit before buffering in memory."""
    raw_cl = request.headers.get("content-length")
    if raw_cl is not None and raw_cl.strip():
        try:
            cl_val = int(raw_cl.strip())
        except ValueError:
            cl_val = -1
        if cl_val > max_bytes:
            raise PayloadTooLargeError(
                f"Request body exceeds maximum JSON size of {max_bytes} bytes.",
                style=style,
            )

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"Request body exceeds maximum JSON size of {max_bytes} bytes.",
                style=style,
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if allow_empty and not raw_bytes.strip():
        return None
    try:
        return json.loads(raw_bytes)
    except Exception as exc:
        raise InvalidRequestError("Request body must be valid JSON.", style=style) from exc


async def cancel_tasks_bounded(
    tasks: Iterable[asyncio.Task[Any]],
    *,
    timeout_s: float = 0.5,
    step_s: float = 0.05,
) -> None:
    """Cancel tasks and re-cancel in short steps up to ``timeout_s`` so cleanup never hangs."""
    task_list = list(tasks)
    pending: set[asyncio.Task[Any]] = {t for t in task_list if not t.done()}
    if pending:
        deadline = time.monotonic() + max(0.0, timeout_s)
        # Shield only this short bounded wait so an outer cancelled anyio CancelScope
        # (e.g. Starlette's StreamingResponse on disconnect) lets child cleanup finish.
        with anyio.CancelScope(shield=True):
            while pending:
                for t in pending:
                    t.cancel()
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                _, pending = await asyncio.wait(pending, timeout=min(step_s, rem))
    for t in task_list:
        if t.done() and not t.cancelled():
            _ = t.exception()


@dataclass
class JobSlot:
    """State for one configured (or unconfigured) job engine."""

    job: str
    engine: BaseEngine | None = None
    warmed: bool = False
    warm_error: str | None = None
    last_probe: EngineHealth | None = None
    last_checked_at: str | None = None


class EngineRegistry:
    """Owns all per-job engines and enforces warm-up, background re-warm, and health probing."""

    def __init__(
        self,
        settings: Settings,
        engines: dict[str, BaseEngine | None] | None = None,
        post_warm_hooks: dict[str, Callable[[], Awaitable[None]]] | None = None,
    ) -> None:
        self._settings = settings
        self._slots: dict[str, JobSlot] = {job: JobSlot(job=job) for job in ALL_JOBS}
        self._warm_locks: dict[str, asyncio.Lock] = {job: asyncio.Lock() for job in ALL_JOBS}
        self._post_warm_hooks: dict[str, Callable[[], Awaitable[None]]] = dict(post_warm_hooks or {})
        self._rewarm_task: asyncio.Task[None] | None = None
        self._rewarm_enabled: bool = False
        if engines is not None:
            for job, engine in engines.items():
                if job not in self._slots:
                    raise ValueError(f"Unknown job name: {job!r}")
                self._slots[job].engine = engine

    def set_post_warm_hook(self, job: str, hook: Callable[[], Awaitable[None]]) -> None:
        if job not in self._slots:
            raise ValueError(f"Unknown job name: {job!r}")
        self._post_warm_hooks[job] = hook

    @classmethod
    def from_settings(cls, settings: Settings) -> "EngineRegistry":
        engines: dict[str, BaseEngine | None] = {job: None for job in ALL_JOBS}

        if settings.chat_engine == "fake":
            engines["chat"] = FakeChatEngine()
        elif settings.chat_engine == "upstream":
            engines["chat"] = OpenAICompatibleChatEngine(
                base_url=settings.llm_base,
                configured_model=settings.llm_model,
                api_key=settings.llm_api_key,
            )

        if settings.embeddings_engine == "fake":
            engines["embeddings"] = FakeEmbeddingEngine()
        if settings.transcription_engine == "fake":
            engines["transcription"] = FakeTranscriptionEngine()
        if settings.realtime_engine == "fake":
            engines["realtime_transcription"] = FakeRealtimeTranscriptionEngine()
        if settings.pii_engine == "fake":
            engines["pii"] = FakePIIEngine()
        if settings.translation_engine == "fake":
            engines["translation"] = FakeTranslationEngine()
        if settings.images_engine == "fake":
            engines["images"] = FakeImageEngine()

        return cls(settings, engines=engines)

    def slot(self, job: str) -> JobSlot:
        return self._slots[job]

    def engine_label(self, job: str) -> str:
        eng = self._slots[job].engine
        return eng.engine_label if eng is not None else "not configured"

    def require_ready(self, job: str, *, style: str = "openai", unconfigured_message: str | None = None) -> Any:
        slot = self._slots[job]
        if slot.engine is None:
            raise EngineNotConfiguredError(job, unconfigured_message, style=style)
        if not slot.warmed:
            # Never leak raw exception text (such as local paths) into unauthenticated 503 bodies.
            public_detail = "initial warm-up failed; check /status or server logs" if slot.warm_error else None
            raise EngineNotReadyError(
                job,
                self._settings.retry_after_s,
                detail=public_detail,
                style=style,
                auto_retry=self._rewarm_enabled,
            )
        return slot.engine

    async def warm_job(self, job: str, *, timeout_s: float) -> dict[str, Any]:
        slot = self._slots[job]
        if slot.engine is None:
            return {"configured": False, "engine": "not configured", "warmed": False, "error": None}
        async with self._warm_locks[job]:
            was_warmed = slot.warmed
            try:
                await asyncio.wait_for(slot.engine.warm(timeout_s=timeout_s), timeout=timeout_s)
                slot.warmed = True
                slot.warm_error = None
            except asyncio.TimeoutError:
                if not was_warmed:
                    slot.warmed = False
                slot.warm_error = f"Warm-up timed out after {timeout_s:.1f}s."
            except Exception as exc:
                if not was_warmed:
                    slot.warmed = False
                slot.warm_error = f"{type(exc).__name__}: {exc}"

            hook = self._post_warm_hooks.get(job)
            if hook is not None and slot.warmed and slot.warm_error is None:
                try:
                    await asyncio.wait_for(hook(), timeout=timeout_s)
                except Exception as exc:
                    _startup_logger.warning("Post-warm hook for '%s' failed: %s", job, type(exc).__name__)

        return {
            "configured": True,
            "engine": slot.engine.engine_label,
            "fake": slot.engine.is_fake,
            "warmed": slot.warmed,
            "error": slot.warm_error,
        }

    async def warm_jobs(self, jobs: list[str] | None = None, *, timeout_s: float | None = None) -> dict[str, dict[str, Any]]:
        target_jobs = list(ALL_JOBS) if jobs is None else jobs
        limit = timeout_s if timeout_s is not None else self._settings.warmup_timeout_s
        results = await asyncio.gather(*(self.warm_job(job, timeout_s=limit) for job in target_jobs))
        return dict(zip(target_jobs, results))

    async def warm_all(self, *, timeout_s: float | None = None) -> dict[str, dict[str, Any]]:
        return await self.warm_jobs(None, timeout_s=timeout_s)

    def unwarmed_configured_jobs(self) -> list[str]:
        return [job for job, slot in self._slots.items() if slot.engine is not None and not slot.warmed]

    def start_rewarm_loop(self) -> None:
        """Start background retries for configured engines that failed initial startup warm-up."""
        if not self._settings.warm_on_startup:
            return
        pending = self.unwarmed_configured_jobs()
        if not pending:
            self._rewarm_enabled = False
            return
        if self._rewarm_task is not None and not self._rewarm_task.done():
            return
        self._rewarm_enabled = True
        self._rewarm_task = asyncio.create_task(self._rewarm_loop(), name="gateway-background-rewarm")

    async def stop_rewarm_loop(self) -> None:
        self._rewarm_enabled = False
        task = self._rewarm_task
        self._rewarm_task = None
        if task is not None:
            await cancel_tasks_bounded([task], timeout_s=1.0)

    async def _rewarm_loop(self) -> None:
        try:
            while self._rewarm_enabled:
                pending = self.unwarmed_configured_jobs()
                if not pending:
                    self._rewarm_enabled = False
                    return
                await asyncio.sleep(float(self._settings.retry_after_s))
                pending = self.unwarmed_configured_jobs()
                if not pending:
                    self._rewarm_enabled = False
                    return
                results = await self.warm_jobs(pending, timeout_s=self._settings.warmup_timeout_s)
                for job, info in results.items():
                    if info["warmed"]:
                        _startup_logger.info("Background warm-up succeeded for '%s' (%s).", job, info["engine"])
                    else:
                        _startup_logger.warning("Background warm-up still failing for '%s': %s", job, info["error"])
        except asyncio.CancelledError:
            raise

    async def probe_job(self, job: str) -> dict[str, Any]:
        slot = self._slots[job]
        limits = self.limits_for(job)
        if slot.engine is None:
            return {
                "configured": False,
                "engine": "not configured",
                "fake": False,
                "warmed": False,
                "probe_ok": False,
                "available": False,
                "model": None,
                "limits": limits,
                "error": None,
                "checked_at": None,
            }

        probe_timeout = self._settings.health_probe_timeout_s
        checked_at = _utc_now_iso()
        try:
            probe = await asyncio.wait_for(slot.engine.health(timeout_s=probe_timeout), timeout=probe_timeout)
        except asyncio.TimeoutError:
            probe = EngineHealth(healthy=False, model=None, error=f"Health probe timed out after {probe_timeout:.1f}s.")
        except Exception as exc:
            probe = EngineHealth(healthy=False, model=None, error=f"{type(exc).__name__}: {exc}")

        slot.last_probe = probe
        slot.last_checked_at = checked_at
        available = bool(slot.warmed and probe.healthy)
        err = probe.error or (None if slot.warmed else (slot.warm_error or "Engine is not warmed up."))
        return {
            "configured": True,
            "engine": slot.engine.engine_label,
            "fake": slot.engine.is_fake,
            "warmed": slot.warmed,
            "probe_ok": probe.healthy,
            "available": available,
            "model": probe.model,
            "limits": limits,
            "error": err,
            "checked_at": checked_at,
        }

    async def probe_all(self) -> dict[str, dict[str, Any]]:
        results = await asyncio.gather(*(self.probe_job(job) for job in ALL_JOBS))
        return dict(zip(ALL_JOBS, results))

    async def close_all(self) -> None:
        await self.stop_rewarm_loop()
        close_timeout = self._settings.health_probe_timeout_s
        for slot in self._slots.values():
            if slot.engine is not None:
                try:
                    await asyncio.wait_for(slot.engine.close(), timeout=close_timeout)
                except Exception:
                    pass

    def limits_for(self, job: str) -> dict[str, Any]:
        s = self._settings
        if job == "chat":
            return {"deadline_s": s.chat_deadline_s}
        if job == "embeddings":
            return {
                "deadline_s": s.embeddings_deadline_s,
                "max_batch_size": s.embed_max_batch_size,
                "max_item_chars": s.embed_max_item_chars,
                "max_total_chars": s.embed_max_total_chars,
            }
        if job == "transcription":
            return {
                "sync_deadline_s": s.transcription_sync_deadline_s,
                "sync_max_bytes": s.transcription_sync_max_bytes,
                "job_deadline_s": s.transcription_job_deadline_s,
                "job_max_bytes": s.transcription_job_max_bytes,
            }
        if job == "realtime_transcription":
            return {
                "max_sessions": s.realtime_max_sessions,
                "max_queue_frames": s.realtime_max_queue_frames,
                "backpressure_policy": s.realtime_backpressure_policy,
                "max_frame_bytes": s.realtime_max_frame_bytes,
                "init_timeout_s": s.realtime_init_timeout_s,
                "stop_flush_timeout_s": s.realtime_stop_flush_timeout_s,
            }
        if job == "pii":
            return {
                "deadline_s": s.pii_deadline_s,
                "chunk_chars": s.pii_chunk_chars,
                "chunk_overlap_chars": s.pii_chunk_overlap_chars,
                "max_chars": s.pii_max_chars,
            }
        if job == "translation":
            return {
                "deadline_s": s.translation_deadline_s,
                "max_parallel": s.translate_parallel,
                "max_batch_size": s.translate_max_batch_size,
                "max_item_chars": s.translate_max_item_chars,
                "max_total_chars": s.translate_max_total_chars,
            }
        if job == "images":
            return {"deadline_s": s.images_deadline_s}
        return {}


def effective_deadline(default_s: float, request: Request | None, *, style: str = "openai") -> float:
    """Allow an optional shorter per-request deadline via X-Request-Deadline-Seconds, clamped to default_s."""
    if request is None:
        return default_s
    raw = request.headers.get("x-request-deadline-seconds")
    if raw is None or raw.strip() == "":
        return default_s
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise InvalidRequestError(
            "Header 'X-Request-Deadline-Seconds' must be a positive number.",
            style=style,
        ) from exc
    if not math.isfinite(val) or val <= 0:
        raise InvalidRequestError(
            "Header 'X-Request-Deadline-Seconds' must be a finite number greater than 0.",
            style=style,
        )
    return min(val, default_s)


async def _await_any(awaitable: Awaitable[T]) -> T:
    return await awaitable


async def _watch_disconnect(request: Request) -> bool:
    """Wait on ``request.receive()`` for ``http.disconnect`` without using anyio CancelScope."""
    if getattr(request, "_is_disconnected", False):
        return True
    receive = getattr(request, "receive", None)
    if not callable(receive):
        return False
    while True:
        try:
            msg = await receive()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Transport has no usable receive channel; do not signal a false disconnect.
            return False
        if isinstance(msg, dict) and msg.get("type") == "http.disconnect":
            if hasattr(request, "_is_disconnected"):
                request._is_disconnected = True
            return True


async def run_with_deadline(
    coro: Awaitable[T],
    *,
    deadline_s: float,
    job: str,
    request: Request | None = None,
    style: str = "openai",
    deadline_hint: str | None = None,
) -> T:
    """Await ``coro`` with a hard deadline and client-disconnect cancellation propagation.

    Call this only after the request body has already been consumed (or on bodyless
    requests) so awaiting ``request.receive()`` does not race with body reads.
    """
    # Watching request.receive() directly avoids Request.is_disconnected()'s
    # pre-cancelled anyio CancelScope, which can swallow native task.cancel().
    # Cancellation is awaited in short re-cancel steps up to a fixed cap so
    # neither a stubborn watcher nor a slow engine cleanup can deadlock a request.
    if not math.isfinite(deadline_s) or deadline_s <= 0:
        close_fn = getattr(coro, "close", None)
        if callable(close_fn):
            close_fn()
        raise DeadlineExceededError(job, deadline_s if math.isfinite(deadline_s) else 0.0, style=style, hint=deadline_hint)

    coro_obj = coro if asyncio.iscoroutine(coro) else _await_any(coro)
    work_task: asyncio.Task[T] = asyncio.create_task(coro_obj)
    watch_task: asyncio.Task[bool] | None = (
        asyncio.create_task(_watch_disconnect(request)) if request is not None else None
    )
    tasks: set[asyncio.Task[Any]] = {work_task}
    if watch_task is not None:
        tasks.add(watch_task)

    deadline_at = time.monotonic() + deadline_s
    try:
        while True:
            rem = deadline_at - time.monotonic()
            if rem <= 0:
                await cancel_tasks_bounded(tasks, timeout_s=0.5)
                raise DeadlineExceededError(job, deadline_s, style=style, hint=deadline_hint)

            done, pending = await asyncio.wait(tasks, timeout=rem, return_when=asyncio.FIRST_COMPLETED)
            if work_task in done:
                if watch_task is not None:
                    await cancel_tasks_bounded([watch_task], timeout_s=0.25)
                return work_task.result()

            if watch_task is not None and watch_task in done:
                tasks.discard(watch_task)
                disconnected = False
                if not watch_task.cancelled() and watch_task.exception() is None:
                    disconnected = bool(watch_task.result())
                watch_task = None
                if disconnected:
                    await cancel_tasks_bounded([work_task], timeout_s=0.5)
                    raise ClientDisconnectedError(job, style=style)
                # Watcher ended without a disconnect event; keep waiting on work_task.
                continue

            # Deadline expired before work finished.
            await cancel_tasks_bounded(pending, timeout_s=0.5)
            raise DeadlineExceededError(job, deadline_s, style=style, hint=deadline_hint)
    except asyncio.CancelledError:
        for task in tasks:
            if not task.done():
                task.cancel()
        try:
            await cancel_tasks_bounded(tasks, timeout_s=0.25)
        except asyncio.CancelledError:
            pass
        raise
