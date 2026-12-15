"""FastAPI application factory for the local AI gateway.

Serves common open interfaces (OpenAI Chat Completions, Responses subset,
Embeddings, Audio Transcriptions + Jobs, Realtime Speech WebSocket, Presidio PII,
LibreTranslate, Image Generations, plus /status, /healthz, and /admin/warm).

Run locally (with uvicorn's HTTP access log disabled and log level set to warning so
neither HTTP access lines nor INFO-level WebSocket handshake lines print client IP
addresses, paths, or query strings to the console):
    uvicorn gateway.app:app --host 127.0.0.1 --port 8100 --no-access-log --log-level warning

HTTP interface code never imports model libraries; all inference runs behind the
engine interfaces in ``gateway.engines.base``.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gateway.config import ALL_JOBS, Settings
from gateway.errors import GatewayError, error_style_for_path
from gateway.logging import CallLogger
from gateway.routes import (
    anthropic,
    chat,
    embeddings,
    images,
    ollama,
    pii,
    realtime,
    responses,
    system,
    transcriptions,
    translate,
)
from gateway.routes.embeddings import TiktokenDecoder, TokenDecoder
from gateway.routes.realtime import RealtimeSessionManager
from gateway.routes.transcriptions import TranscriptionJobManager
from gateway.runtime import EngineRegistry

_startup_logger = logging.getLogger("fireside.startup")


def _job_for_path(path: str) -> str:
    if (path.startswith("/v1/chat") or path == "/v1/models"
            or (path.startswith("/openai/deployments/") and path.endswith("/chat/completions"))):
        return "chat"
    if path.startswith("/v1/responses"):
        return "responses"
    if path.startswith("/v1/messages"):
        return "anthropic_messages"
    if path.startswith(("/api/chat", "/api/tags")):
        return "ollama"
    if path.startswith("/v1/embeddings"):
        return "embeddings"
    if path.startswith("/v1/audio/transcription-jobs"):
        return "transcription_job"
    if path.startswith("/v1/audio/transcriptions"):
        return "transcription"
    if path.startswith("/v1/pii"):
        return "pii"
    if path.startswith(("/v1/translate", "/v1/detect", "/v1/languages")):
        return "translation"
    if path.startswith("/v1/images"):
        return "images"
    if path == "/status":
        return "status"
    if path == "/admin/warm":
        return "admin_warm"
    return "http"


def _outcome_for_status(status_code: int) -> str:
    if status_code < 400:
        return "ok"
    if status_code == 401:
        return "unauthorized"
    if status_code == 499:
        return "cancelled"
    if status_code == 501:
        return "not_implemented"
    if status_code == 503:
        return "not_ready"
    if status_code == 504:
        return "timeout"
    if 400 <= status_code < 500:
        return "rejected"
    return "error"


def _engine_label_for_job(registry: EngineRegistry, job: str) -> str:
    if job in ALL_JOBS:
        return registry.engine_label(job)
    if job in ("responses", "anthropic_messages", "ollama"):
        return registry.engine_label("chat")
    if job == "transcription_job":
        return registry.engine_label("transcription")
    return "gateway"


class _CallLogMiddleware:
    """Pure ASGI middleware ensuring every HTTP call (except /healthz) writes one call-log line.

    Using a pure ASGI middleware instead of BaseHTTPMiddleware avoids wrapping ``receive``
    in anyio task groups and waits for streaming bodies to finish before checking ``_call_logged``.
    """

    def __init__(self, app: ASGIApp, *, registry: EngineRegistry, call_logger: CallLogger) -> None:
        self.app = app
        self._registry = registry
        self._call_logger = call_logger

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        state["_call_logged"] = False
        state["_error_code"] = None
        t0 = time.monotonic()
        state["_call_t0"] = t0
        status_code = 500

        async def _send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, _send_wrapper)
        except ClientDisconnect:
            status_code = 499
            state["_error_code"] = "client_disconnected"
        finally:
            path = scope.get("path", "")
            if not state.get("_call_logged", False) and path != "/healthz":
                job = _job_for_path(path)
                err_code = state.get("_error_code") or ("internal_error" if status_code == 500 else None)
                self._call_logger.record(
                    job=job,
                    engine=_engine_label_for_job(self._registry, job),
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                    outcome=_outcome_for_status(status_code),
                    status_code=status_code,
                    error_code=err_code,
                )
                state["_call_logged"] = True


def _format_error_payload(path: str, *, message: str, error_type: str, code: str) -> dict[str, Any]:
    style = error_style_for_path(path)
    if style == "flat":
        return {"error": message, "code": code}
    if style == "anthropic":
        return {"type": "error", "error": {"type": error_type, "message": message}}
    return {"error": {"message": message, "type": error_type, "code": code}}


def create_app(
    *,
    settings: Settings | None = None,
    registry: EngineRegistry | None = None,
    token_decoder: TokenDecoder | None = None,
) -> FastAPI:
    """Create an isolated FastAPI gateway instance with its own settings and engine registry."""
    cfg = settings if settings is not None else Settings.from_env()
    reg = registry if registry is not None else EngineRegistry.from_settings(cfg)
    call_logger = CallLogger(cfg.resolved_log_path())
    decoder = token_decoder if token_decoder is not None else TiktokenDecoder(cache_dir=cfg.tiktoken_cache_dir)
    job_manager = TranscriptionJobManager(cfg, reg, call_logger)
    rt_manager = RealtimeSessionManager(cfg.realtime_max_sessions)

    warm_offline = getattr(decoder, "warm_offline", None)
    if callable(warm_offline):
        async def _warm_tiktoken() -> None:
            await asyncio.to_thread(warm_offline)

        reg.set_post_warm_hook("embeddings", _warm_tiktoken)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        job_manager.recover_from_disk()
        job_manager.start()
        if cfg.warm_on_startup:
            results = await reg.warm_all(timeout_s=cfg.warmup_timeout_s)
            for job_name, info in results.items():
                if not info["configured"]:
                    continue
                if info["warmed"]:
                    _startup_logger.info("Startup warm-up succeeded for '%s' (%s).", job_name, info["engine"])
                else:
                    _startup_logger.warning("Startup warm-up failed for '%s': %s", job_name, info["error"])
            reg.start_rewarm_loop()
        try:
            yield
        finally:
            await reg.stop_rewarm_loop()
            await job_manager.stop()
            await reg.close_all()

    # Disable built-in /docs, /redoc, and /openapi.json so they neither bypass bearer auth
    # nor load UI scripts from public CDNs.
    application = FastAPI(
        title="fireside-stack gateway",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    application.state.settings = cfg
    application.state.registry = reg
    application.state.call_logger = call_logger
    application.state.token_decoder = decoder
    application.state.transcription_jobs = job_manager
    application.state.realtime_sessions = rt_manager
    application.state.translate_semaphore = asyncio.Semaphore(cfg.translate_parallel)
    application.add_middleware(_CallLogMiddleware, registry=reg, call_logger=call_logger)

    @application.exception_handler(GatewayError)
    async def _handle_gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        request.state._error_code = exc.code
        return exc.to_response()

    @application.exception_handler(RequestValidationError)
    async def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        request.state._error_code = "invalid_request"
        msg = f"Invalid request: {exc.errors()[0].get('msg', 'validation failed') if exc.errors() else 'validation failed'}"
        return JSONResponse(
            _format_error_payload(
                request.url.path,
                message=msg,
                error_type="invalid_request_error",
                code="invalid_request",
            ),
            status_code=400,
        )

    @application.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = f"http_{exc.status_code}"
        request.state._error_code = code
        msg = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return JSONResponse(
            _format_error_payload(
                request.url.path,
                message=msg,
                error_type="http_error",
                code=code,
            ),
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @application.exception_handler(Exception)
    async def _handle_unexpected(request: Request, _exc: Exception) -> JSONResponse:
        if not getattr(request.state, "_call_logged", False) and request.url.path != "/healthz":
            t0 = getattr(request.state, "_call_t0", time.monotonic())
            job = _job_for_path(request.url.path)
            eng_label = reg.engine_label(job) if job in ALL_JOBS else "gateway"
            call_logger.record(
                job=job,
                engine=eng_label,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome="error",
                status_code=500,
                error_code="internal_error",
            )
            request.state._call_logged = True
        return JSONResponse(
            _format_error_payload(
                request.url.path,
                message="Internal gateway error.",
                error_type="internal_error",
                code="internal_error",
            ),
            status_code=500,
        )

    application.include_router(system.public_router)
    application.include_router(system.admin_router)
    application.include_router(chat.router)
    application.include_router(chat.azure_router)
    application.include_router(responses.router)
    application.include_router(anthropic.router)
    application.include_router(ollama.router)
    application.include_router(embeddings.router)
    application.include_router(transcriptions.router)
    application.include_router(realtime.router)
    application.include_router(pii.router)
    application.include_router(translate.router)
    application.include_router(images.router)

    return application


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Create the module-level ASGI app lazily so importing ``create_app`` has no env side effects."""
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
