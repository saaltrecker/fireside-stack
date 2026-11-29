"""Liveness, live status probing, and explicit engine warm-up routes.

Endpoints:
  GET  /healthz      Unauthenticated process liveness check
  GET  /status       Live health probe per job (never claims available without probing)
  POST /admin/warm   Warm all configured engines or a named subset
"""
from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from gateway.auth import require_auth
from gateway.config import ALL_JOBS, Settings
from gateway.errors import InvalidRequestError
from gateway.logging import CallLogger
from gateway.runtime import EngineRegistry, mark_call_logged, read_json_body

public_router = APIRouter()
admin_router = APIRouter(dependencies=[Depends(require_auth)])


@public_router.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse({"status": "alive"}, status_code=200)


@admin_router.get("/status")
async def status(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()
    jobs_status = await registry.probe_all()

    configured_jobs = [info for info in jobs_status.values() if info["configured"]]
    if not configured_jobs:
        overall = "not_configured"
    elif all(info["available"] for info in configured_jobs):
        overall = "ok"
    elif any(info["available"] for info in configured_jobs):
        overall = "degraded"
    else:
        overall = "not_ready"

    resp = JSONResponse(
        {
            "status": overall,
            "auth_enabled": bool(settings.api_key),
            "auth_note": (
                "bearer token required"
                if settings.api_key
                else "disabled (default is for a trusted local network only)"
            ),
            "jobs": jobs_status,
        },
        status_code=200,
    )
    call_logger.record(
        job="status",
        engine="registry",
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"configured": len(configured_jobs)},
    )
    mark_call_logged(request)
    return resp


@admin_router.post("/admin/warm")
async def admin_warm(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    target_jobs: list[str] | None = None
    body: Any = await read_json_body(request, allow_empty=True)
    if body is not None:
        if not isinstance(body, dict):
            raise InvalidRequestError("Request body must be a JSON object.")
        unknown_fields = sorted(set(body.keys()) - {"jobs"})
        if unknown_fields:
            raise InvalidRequestError(
                f"Unsupported field(s) for /admin/warm: {', '.join(unknown_fields)}.",
                code="unsupported_field",
            )
        if "jobs" in body and body["jobs"] is not None:
            raw_jobs = body["jobs"]
            if not isinstance(raw_jobs, list) or not all(isinstance(j, str) for j in raw_jobs):
                raise InvalidRequestError("Field 'jobs' must be an array of job name strings.")
            unknown = sorted({j for j in raw_jobs if j not in ALL_JOBS})
            if unknown:
                raise InvalidRequestError(
                    f"Unknown job name(s): {', '.join(unknown)}. Valid jobs: {', '.join(ALL_JOBS)}."
                )
            target_jobs = list(dict.fromkeys(raw_jobs))

    results = await registry.warm_jobs(target_jobs, timeout_s=settings.warmup_timeout_s)
    failed = [
        job
        for job, info in results.items()
        if info["configured"] and (not info["warmed"] or info["error"] is not None)
    ]
    status_code = 503 if failed else 200

    resp = JSONResponse({"status": "ok" if not failed else "failed", "jobs": results}, status_code=status_code)
    call_logger.record(
        job="admin_warm",
        engine="registry",
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok" if not failed else "error",
        status_code=status_code,
        sizes={"jobs": len(results), "failed": len(failed)},
        error_code="warmup_failed" if failed else None,
    )
    mark_call_logged(request)
    return resp
