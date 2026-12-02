"""Structured JSONL call logger.

Writes one JSON line per HTTP call (excluding ``/healthz`` liveness probes),
per WebSocket session, and per asynchronous transcription job run with timestamp,
job, engine, numeric sizes, duration, and outcome. Never logs request text,
response text, file names, query strings, or IP addresses.
Log write failures are caught and warned via standard logging so they never break a request.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_logger = logging.getLogger("fireside.calls")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _clean_sizes(sizes: dict[str, Any] | None) -> dict[str, int | float | bool]:
    """Keep only numeric/boolean size counters so content or file names can never enter the log."""
    if not sizes:
        return {}
    out: dict[str, int | float | bool] = {}
    for key, val in sizes.items():
        if isinstance(val, bool):
            out[str(key)] = val
        elif isinstance(val, (int, float)):
            out[str(key)] = val
    return out


class CallLogger:
    """Thread-safe JSONL metadata logger."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self,
        *,
        job: str,
        engine: str,
        duration_ms: float,
        outcome: str,
        status_code: int,
        sizes: dict[str, Any] | None = None,
        model: str | None = None,
        requested_model: str | None = None,
        aliased: bool = False,
        error_code: str | None = None,
        ws_close_code: int | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "ts": _utc_now_iso(),
            "job": job,
            "engine": engine,
            "sizes": _clean_sizes(sizes),
            "duration_ms": round(max(0.0, float(duration_ms)), 1),
            "outcome": outcome,
            "status_code": int(status_code),
        }
        if model:
            entry["model"] = str(model)
        # Record the requested model whenever a request was aliased or fell back to another model,
        # so call logs show what a client platform asked for alongside the local model that served it.
        req_str = str(requested_model).strip() if requested_model else ""
        if req_str and (aliased or (model and req_str != str(model))):
            entry["requested_model"] = req_str
            entry["aliased"] = True
        if error_code:
            entry["error_code"] = str(error_code)
        if ws_close_code is not None:
            entry["ws_close_code"] = int(ws_close_code)

        line = json.dumps(entry, ensure_ascii=True) + "\n"
        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError as exc:
            _logger.warning("Failed to append call log entry: %s", type(exc).__name__)
