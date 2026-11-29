"""Image generation interface: POST /v1/images/generations (OpenAI shape).

Answers HTTP 501 with a plain message unless an image engine is explicitly configured
(image generation belongs to the workstation tier).
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from gateway.auth import require_auth
from gateway.config import Settings
from gateway.engines.base import ImageEngine, ImageGenerationRequest
from gateway.errors import GatewayError, InvalidRequestError, UpstreamResponseError
from gateway.logging import CallLogger
from gateway.runtime import (
    EngineRegistry,
    effective_deadline,
    mark_call_logged,
    read_json_body,
    run_with_deadline,
    validate_model_name,
)

router = APIRouter(dependencies=[Depends(require_auth)])

SUPPORTED_IMAGE_FIELDS: frozenset[str] = frozenset({"prompt", "n", "size", "response_format", "model"})
SUPPORTED_SIZES: frozenset[str] = frozenset({"512x512", "1024x1024", "1024x1536", "1536x1024"})
UNCONFIGURED_MESSAGE = (
    "Image generation is not configured on this gateway (image generation belongs to the workstation tier)."
)


@router.post("/v1/images/generations")
async def generate_images(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    try:
        engine: ImageEngine = registry.require_ready(
            "images",
            unconfigured_message=UNCONFIGURED_MESSAGE,
        )
    except GatewayError as exc:
        call_logger.record(
            job="images",
            engine=registry.engine_label("images"),
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="not_implemented" if exc.status_code == 501 else "not_ready",
            status_code=exc.status_code,
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise

    deadline_s = effective_deadline(settings.images_deadline_s, request)
    body = await read_json_body(request)
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.")

    unknown = sorted(set(body.keys()) - SUPPORTED_IMAGE_FIELDS)
    if unknown:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/images/generations: {', '.join(unknown)}.",
            code="unsupported_field",
        )

    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise InvalidRequestError("Field 'prompt' must be a non-empty string.")
    try:
        prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidRequestError("Field 'prompt' contains invalid Unicode surrogate characters.") from exc

    n = body.get("n", 1)
    if n is None:
        n = 1
    if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= 4):
        raise InvalidRequestError("Field 'n' must be an integer between 1 and 4.")

    raw_size = body.get("size")
    if raw_size is None:
        size = "1024x1024"
    elif isinstance(raw_size, str):
        size = raw_size.strip()
    else:
        raise InvalidRequestError("Field 'size' must be a string.")
    if size not in SUPPORTED_SIZES:
        raise InvalidRequestError(
            f"Unsupported size {size!r}; supported sizes: {', '.join(sorted(SUPPORTED_SIZES))}."
        )

    raw_fmt = body.get("response_format")
    if raw_fmt is None:
        response_format = "b64_json"
    elif isinstance(raw_fmt, str):
        response_format = raw_fmt.strip()
    else:
        raise InvalidRequestError("Field 'response_format' must be a string.")
    if response_format != "b64_json":
        raise InvalidRequestError(
            f"Unsupported response_format {response_format!r}; only 'b64_json' is supported."
        )

    model_str = validate_model_name(body.get("model"))
    model = model_str or None

    req = ImageGenerationRequest(
        prompt=prompt,
        n=n,
        size=size,
        response_format="b64_json",
        model=model,
    )

    try:
        result = await run_with_deadline(
            engine.generate(req, timeout_s=deadline_s),
            deadline_s=deadline_s,
            job="images",
            request=request,
        )
    except GatewayError as exc:
        outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
        call_logger.record(
            job="images",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"prompt_chars": len(prompt), "n": n},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="images",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={"prompt_chars": len(prompt), "n": n},
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(f"Image engine failed ({type(exc).__name__}).", code="engine_error") from exc

    resp = JSONResponse(
        {
            "created": result.created,
            "model": result.model,
            "data": [{"b64_json": img} for img in result.images_b64],
        },
        status_code=200,
    )
    call_logger.record(
        job="images",
        engine=engine.engine_label,
        model=result.model,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"prompt_chars": len(prompt), "n": len(result.images_b64)},
    )
    mark_call_logged(request)
    return resp
