"""Minimal Ollama endpoints for Pol.is topic naming: POST /api/chat and GET /api/tags.

Translates non-streaming Ollama chat requests onto the gateway's chat completions
pipeline so ``delphi/umap_narrative/topic_naming.py`` (via ``LLM_PROVIDER=ollama``
and ``OLLAMA_HOST``) can run against a local OpenAI-compatible model server without
running a separate Ollama daemon. ``GET /api/tags`` lists available local models
plus configured aliases in compact JSON so both ``ollama.Client.list()`` and
``delphi/scripts/setup_ollama.sh`` recognise aliased models as already present.

Supported POST /api/chat fields:
  model, messages (roles system/user/assistant with string content), stream
  (must be false), options, format ("" / "json" / JSON Schema object),
  keep_alive, think, tools (empty list only, sent by ollama-python).

Streaming, tools, image inputs, and unknown fields return HTTP 400 in flat
``{"error": "...", "code": "..."}`` format (parsed by ``ollama.ResponseError``).
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from gateway.auth import require_auth
from gateway.config import Settings
from gateway.engines.base import ChatEngine
from gateway.errors import GatewayError, InvalidRequestError, UpstreamResponseError
from gateway.logging import CallLogger
from gateway.routes.chat import compile_offline_schema_validator, execute_chat_completion
from gateway.runtime import (
    EngineRegistry,
    effective_deadline,
    mark_call_logged,
    read_json_body,
    run_with_deadline,
    validate_model_name,
)

router = APIRouter(dependencies=[Depends(require_auth)])

SUPPORTED_OLLAMA_CHAT_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "messages",
        "stream",
        "options",
        "format",
        "keep_alive",
        "think",
        "tools",
    }
)

_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})
_EPOCH_ISO = "1970-01-01T00:00:00Z"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _check_finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise InvalidRequestError(f"Field '{name}' must be a finite number.", style="flat")
    return float(val)


def translate_ollama_to_chat(body: Any, settings: Settings) -> tuple[dict[str, Any], list[str]]:
    """Validate a non-streaming Ollama ``/api/chat`` request and translate it to Chat Completions."""
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.", style="flat")

    if "tools" in body and body["tools"] != []:
        raise InvalidRequestError("Tools are not supported on /api/chat.", code="unsupported_field", style="flat")
    unknown = sorted(set(body.keys()) - SUPPORTED_OLLAMA_CHAT_FIELDS)
    if unknown:
        raise InvalidRequestError(
            f"Unsupported field(s) for /api/chat: {', '.join(unknown)}.",
            code="unsupported_field",
            style="flat",
        )

    model = validate_model_name(body.get("model"), style="flat")
    if not model:
        raise InvalidRequestError("Field 'model' is required.", style="flat")

    stream = body.get("stream")
    if stream is not None:
        if not isinstance(stream, bool):
            raise InvalidRequestError("Field 'stream' must be a boolean.", style="flat")
        if stream:
            raise InvalidRequestError(
                "Streaming is not supported on /api/chat.",
                code="unsupported_parameter",
                style="flat",
            )

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise InvalidRequestError("Field 'messages' must be a non-empty array.", style="flat")

    adaptations: list[str] = []
    chat_messages: list[dict[str, Any]] = []
    dropped_empty_system = False

    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise InvalidRequestError(f"messages[{idx}] must be an object.", style="flat")
        role = msg.get("role")
        if role not in ("system", "user", "assistant"):
            raise InvalidRequestError(
                f"messages[{idx}].role must be one of system, user, assistant.",
                style="flat",
            )
        if msg.get("images"):
            raise InvalidRequestError(
                f"Image inputs in messages[{idx}] are not supported on /api/chat.",
                code="unsupported_content_type",
                style="flat",
            )
        if msg.get("tool_calls"):
            raise InvalidRequestError(
                f"Tool calls in messages[{idx}] are not supported on /api/chat.",
                code="unsupported_field",
                style="flat",
            )
        # ollama-python 0.6.1 drops falsy fields, including an empty system prompt.
        content = msg.get("content", "" if role == "system" else None)
        if not isinstance(content, str):
            raise InvalidRequestError(f"messages[{idx}].content must be a string.", style="flat")
        # Pol.is topic_naming calls get_response("", prompt), producing an empty system message.
        if role == "system" and content == "":
            dropped_empty_system = True
            continue
        chat_messages.append({"role": role, "content": content})

    if dropped_empty_system:
        adaptations.append("dropped:empty_system_message")

    if not chat_messages:
        raise InvalidRequestError("Field 'messages' must contain at least one non-empty message.", style="flat")

    chat_payload: dict[str, Any] = {
        "model": model,
        "messages": chat_messages,
        "stream": False,
    }

    if "options" in body and body["options"] is not None:
        opts = body["options"]
        if not isinstance(opts, dict):
            raise InvalidRequestError("Field 'options' must be an object.", style="flat")
        for key, val in opts.items():
            if val is None:
                continue
            if key == "temperature":
                chat_payload["temperature"] = _check_finite_number(val, "options.temperature")
            elif key == "top_p":
                chat_payload["top_p"] = _check_finite_number(val, "options.top_p")
            elif key == "num_predict":
                if isinstance(val, bool) or not isinstance(val, int):
                    raise InvalidRequestError("Field 'options.num_predict' must be an integer.", style="flat")
                if val > 0:
                    chat_payload["max_tokens"] = val
                    adaptations.append("options.num_predict->max_tokens")
                else:
                    adaptations.append("dropped:options.num_predict")
            elif key == "stop":
                if isinstance(val, str):
                    chat_payload["stop"] = [val]
                elif isinstance(val, list) and all(isinstance(s, str) for s in val):
                    chat_payload["stop"] = val
                else:
                    raise InvalidRequestError("Field 'options.stop' must be a string or list of strings.", style="flat")
            elif key == "seed":
                if isinstance(val, bool) or not isinstance(val, int):
                    raise InvalidRequestError("Field 'options.seed' must be an integer.", style="flat")
                chat_payload["seed"] = val
            else:
                adaptations.append(f"dropped:options.{key}")

    if "format" in body and body["format"] is not None:
        fmt = body["format"]
        if fmt == "":
            pass
        elif fmt == "json":
            chat_payload["response_format"] = {"type": "json_object"}
            adaptations.append("format:json->response_format")
        elif isinstance(fmt, dict):
            try:
                compile_offline_schema_validator(fmt)
            except GatewayError as exc:
                exc.style = "flat"
                raise
            chat_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "ollama_format",
                    "strict": True,
                    "schema": fmt,
                },
            }
            adaptations.append("format:json_schema->response_format")
        else:
            raise InvalidRequestError(
                "Field 'format' must be '', 'json', or a JSON Schema object.",
                style="flat",
            )

    if "keep_alive" in body and body["keep_alive"] is not None:
        adaptations.append("dropped:keep_alive")

    if "think" in body and body["think"] is not None:
        think_val = body["think"]
        if isinstance(think_val, str) and think_val.strip().lower() in _EFFORT_LEVELS and settings.llm_forward_reasoning_effort:
            chat_payload["reasoning_effort"] = think_val.strip().lower()
            adaptations.append("think->reasoning_effort")
        elif isinstance(think_val, (bool, str)):
            adaptations.append("dropped:think")
        else:
            raise InvalidRequestError("Field 'think' must be a boolean or effort level string.", style="flat")

    return chat_payload, adaptations


def _chat_result_to_ollama_response(chat_result: dict[str, Any], fallback_model: str) -> dict[str, Any]:
    """Convert a cleaned OpenAI chat completion response to an Ollama ``ChatResponse`` payload."""
    choice0 = (chat_result.get("choices") or [{}])[0]
    message = choice0.get("message") or {}
    content_text = message.get("content")
    text = content_text if isinstance(content_text, str) else ""
    finish_reason = choice0.get("finish_reason")
    model = str(chat_result.get("model") or fallback_model or "")

    out: dict[str, Any] = {
        "model": model,
        "created_at": _utc_now_iso(),
        "message": {"role": "assistant", "content": text},
        "done": True,
        "done_reason": "length" if finish_reason == "length" else "stop",
    }
    usage = chat_result.get("usage")
    if isinstance(usage, dict):
        if isinstance(usage.get("prompt_tokens"), int):
            out["prompt_eval_count"] = usage["prompt_tokens"]
        if isinstance(usage.get("completion_tokens"), int):
            out["eval_count"] = usage["completion_tokens"]
    return out


@router.get("/api/tags")
async def list_tags(request: Request) -> JSONResponse:
    """List local chat models plus configured aliases in Ollama ``/api/tags`` shape."""
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: ChatEngine = registry.require_ready("chat", style="flat")
    deadline_s = effective_deadline(settings.chat_deadline_s, request, style="flat")
    try:
        models = await run_with_deadline(
            engine.list_models(timeout_s=deadline_s),
            deadline_s=deadline_s,
            job="ollama",
            request=request,
        )
    except GatewayError as exc:
        exc.style = "flat"
        call_logger.record(
            job="ollama",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error"),
            status_code=exc.status_code,
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="ollama",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(
            f"Chat engine failed ({type(exc).__name__}).",
            code="engine_error",
            style="flat",
        ) from exc

    non_embed = [m for m in models if "embed" not in m.id.lower()]
    listed = non_embed if non_embed else models
    model_ids: list[str] = []
    seen: set[str] = set()
    for m in listed:
        if m.id and m.id not in seen:
            model_ids.append(m.id)
            seen.add(m.id)
    for alias_id in settings.llm_model_aliases:
        if alias_id not in seen:
            model_ids.append(alias_id)
            seen.add(alias_id)

    tag_entries = [
        {
            "name": mid,
            "model": mid,
            "modified_at": _EPOCH_ISO,
            "size": 0,
            "digest": "",
            "details": {},
        }
        for mid in model_ids
    ]

    call_logger.record(
        job="ollama",
        engine=engine.engine_label,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"models": len(tag_entries)},
    )
    mark_call_logged(request)
    return JSONResponse({"models": tag_entries}, status_code=200)


@router.post("/api/chat")
async def ollama_chat(request: Request) -> JSONResponse:
    """Serve non-streaming Ollama ``/api/chat`` calls via the configured local chat engine."""
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: ChatEngine = registry.require_ready("chat", style="flat")
    deadline_s = effective_deadline(settings.chat_deadline_s, request, style="flat")

    raw_body = await read_json_body(request, style="flat")
    chat_payload, pre_adaptations = translate_ollama_to_chat(raw_body, settings)
    requested_model = str(chat_payload.get("model") or "")
    input_chars = sum(len(str(m.get("content", ""))) for m in chat_payload["messages"])

    resolution: dict[str, Any] = {
        "requested_model": requested_model,
        "resolved_model": "",
        "aliased": bool(requested_model and requested_model in settings.llm_model_aliases),
    }

    try:
        chat_result, chat_adaptations, retries = await execute_chat_completion(
            engine=engine,
            body=chat_payload,
            settings=settings,
            deadline_s=deadline_s,
            request=request,
            resolution_out=resolution,
        )
    except GatewayError as exc:
        exc.style = "flat"
        outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
        call_logger.record(
            job="ollama",
            engine=engine.engine_label,
            model=str(resolution.get("resolved_model") or "") or None,
            requested_model=requested_model or None,
            aliased=bool(resolution.get("aliased")),
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"input_chars": input_chars, "stream": False},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="ollama",
            engine=engine.engine_label,
            model=str(resolution.get("resolved_model") or "") or None,
            requested_model=requested_model or None,
            aliased=bool(resolution.get("aliased")),
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={"input_chars": input_chars, "stream": False},
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(
            f"Chat engine failed ({type(exc).__name__}).",
            code="engine_error",
            style="flat",
        ) from exc

    resp_obj = _chat_result_to_ollama_response(chat_result, str(resolution.get("resolved_model") or ""))
    all_adaptations = [*pre_adaptations, *chat_adaptations]
    headers: dict[str, str] = {}
    if all_adaptations:
        headers["X-Gateway-Adapted-Params"] = ",".join(all_adaptations)

    usage = chat_result.get("usage") or {}
    call_logger.record(
        job="ollama",
        engine=engine.engine_label,
        model=resp_obj["model"],
        requested_model=requested_model or None,
        aliased=bool(resolution.get("aliased")),
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={
            "input_chars": input_chars,
            "retries": retries,
            "stream": False,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        },
    )
    mark_call_logged(request)
    return JSONResponse(resp_obj, status_code=200, headers=headers)
