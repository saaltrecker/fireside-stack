"""Shared test helpers and per-test hang watchdog for isolated gateway tests.

Every test creates its own Settings, EngineRegistry, temp data directory, and
temp call log so no global state leaks between tests and no files outside
pytest's tmp_path are touched.
"""
from __future__ import annotations

import faulthandler
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.config import ALL_JOBS, Settings
from gateway.engines.base import BaseEngine
from gateway.engines.fakes import (
    FakeChatEngine,
    FakeEmbeddingEngine,
    FakePIIEngine,
    FakeRealtimeTranscriptionEngine,
    FakeTranscriptionEngine,
    FakeTranslationEngine,
)
from gateway.routes.embeddings import TokenDecoder
from gateway.runtime import EngineRegistry


def _dup_real_stderr_fd() -> int | None:
    """Return a duplicated file descriptor for the real stderr stream, or None if unavailable."""
    for stream in (sys.stderr, sys.__stderr__):
        if stream is None:
            continue
        try:
            fd = stream.fileno()
        except (OSError, ValueError, AttributeError):
            continue
        if fd >= 0:
            try:
                return os.dup(fd)
            except OSError:
                continue
    return None


@pytest.fixture(scope="session")
def _watchdog_stderr_fd(request: pytest.FixtureRequest) -> Iterator[int | None]:
    """Duplicate the real stderr descriptor outside pytest's default fd capture.

    Under pytest's default fd capture, fd 2 is redirected onto a temporary file
    that is discarded if ``faulthandler`` exits via ``_exit(1)``. Taking a dup
    while capture is suspended keeps the watchdog writing directly to the
    caller's stderr.
    """
    capman = request.config.pluginmanager.getplugin("capturemanager")
    dup_fd: int | None = None
    if capman is not None and hasattr(capman, "global_and_fixture_disabled"):
        with capman.global_and_fixture_disabled():
            dup_fd = _dup_real_stderr_fd()
    else:
        dup_fd = _dup_real_stderr_fd()

    try:
        yield dup_fd
    finally:
        if dup_fd is not None:
            try:
                os.close(dup_fd)
            except OSError:
                pass


@pytest.fixture(autouse=True)
def _per_test_timeout(_watchdog_stderr_fd: int | None) -> Iterator[None]:
    """Abort any hanging test after FS_TEST_TIMEOUT_S seconds without external plugins.

    Uses Python's built-in C-level ``faulthandler.dump_traceback_later(..., exit=True)``
    watchdog thread so even a test blocked inside a C lock wait (such as TestClient's
    portal future wait) dumps every thread's Python stack trace to the uncaptured
    stderr descriptor and terminates the whole pytest process immediately with exit
    code 1 (remaining tests, fixture teardown, and summary output do not run).
    """
    raw = os.environ.get("FS_TEST_TIMEOUT_S", "20")
    try:
        timeout_s = max(1.0, float(raw))
    except ValueError:
        timeout_s = 20.0
    if _watchdog_stderr_fd is not None:
        faulthandler.dump_traceback_later(timeout_s, exit=True, file=_watchdog_stderr_fd)
    else:
        faulthandler.dump_traceback_later(timeout_s, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def ws_receive_json(ws: Any, *, timeout_s: float = 5.0) -> dict[str, Any]:
    """Receive one JSON WebSocket event with a bounded timeout so missing events fail fast."""
    async def _recv() -> dict[str, Any]:
        with anyio.fail_after(timeout_s):
            return await ws._send_rx.receive()

    message = ws.portal.call(_recv)
    ws._raise_on_close(message)
    text = message["text"]
    return json.loads(text)


def ws_expect_close(ws: Any, *, timeout_s: float = 5.0) -> int:
    """Wait for the server's ``websocket.close`` frame within ``timeout_s`` and return its code."""
    async def _recv() -> dict[str, Any]:
        with anyio.fail_after(timeout_s):
            return await ws._send_rx.receive()

    message = ws.portal.call(_recv)
    assert message["type"] == "websocket.close", f"Expected websocket.close, got {message!r}"
    return int(message.get("code", 1000))


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data_dir = tmp_path / "data"
    log_path = tmp_path / "calls.jsonl"
    base: dict[str, Any] = {
        "data_dir": str(data_dir),
        "log_path": str(log_path),
        "warm_on_startup": True,
    }
    base.update(overrides)
    return Settings(**base)


def make_fake_engines(**overrides: BaseEngine | None) -> dict[str, BaseEngine | None]:
    engines: dict[str, BaseEngine | None] = {
        "chat": FakeChatEngine(),
        "embeddings": FakeEmbeddingEngine(),
        "transcription": FakeTranscriptionEngine(),
        "realtime_transcription": FakeRealtimeTranscriptionEngine(),
        "pii": FakePIIEngine(),
        "translation": FakeTranslationEngine(),
        "images": None,
    }
    for job, eng in overrides.items():
        if job not in ALL_JOBS:
            raise ValueError(f"Unknown job: {job}")
        engines[job] = eng
    return engines


def build_app(
    tmp_path: Path,
    *,
    engines: dict[str, BaseEngine | None] | None = None,
    token_decoder: TokenDecoder | None = None,
    **setting_overrides: Any,
) -> FastAPI:
    settings = make_settings(tmp_path, **setting_overrides)
    reg = EngineRegistry(settings, engines=engines if engines is not None else make_fake_engines())
    return create_app(settings=settings, registry=reg, token_decoder=token_decoder)


def open_client(app: FastAPI) -> TestClient:
    return TestClient(app)
