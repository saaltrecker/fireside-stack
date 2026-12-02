"""Minimal Anthropic Messages API subset: POST /v1/messages.

Translates non-streaming Anthropic Messages requests onto the gateway's chat
completions pipeline so Anthropic-only callers (such as Pol.is collective
statements, Pol.is narrative reports with ``model=claude``, and standalone
``polis-topic-names`` runs) can target a local OpenAI-compatible model server
via ``ANTHROPIC_BASE_URL`` while reusing model aliases, deadlines, disconnect
cancellation, reasoning stripping, and offline JSON-schema validation.

Supported top-level fields:
  model, max_tokens, messages (string or text blocks), system (string or text
  blocks), temperature, top_p, stop_sequences, stream (must be false),
  output_config (effort and/or json_schema format), thinking, metadata.

Streaming, tools, non-text content blocks, and unknown fields return HTTP 400
in the Anthropic ``{"type": "error", "error": {"type", "message"}}`` shape.
"""
from __future__ import annotations

import math
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from gateway.auth import require_anthropic_auth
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
    validate_model_name,
)

router = APIRouter(dependencies=[Depends(require_anthropic_auth)])

SUPPORTED_MESSAGE_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "max_tokens",
        "messages",
        "system",
        "temperature",
        "top_p",
        "stop_sequences",
        "stream",
        "output_config",
        "thinking",
        "metadata",
    }
)

_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})


def _extract_text_content(raw: Any, field_label: str, *, allow_empty: bool = False) -> str:
    """Extract plain text from an Anthropic string or list of ``{"type": "text"}`` blocks."""
    if isinstance(raw, str):
        if not allow_empty and not raw:
            raise InvalidRequestError(f"Field '{field_label}' must not be empty.", style="anthropic")
        return raw
    if isinstance(raw, list):
        if not raw and not allow_empty:
            raise InvalidRequestError(f"Field '{field_label}' must be a non-empty list of text blocks.", style="anthropic")
        parts: list[str] = []
        for idx, block in enumerate(raw):
            if not isinstance(block, dict):
                raise InvalidRequestError(f"{field_label}[{idx}] must be an object.", style="anthropic")
            btype = block.get("type")
            if btype != "text":
                raise InvalidRequestError(
                    f"Unsupported content block type {btype!r} at {field_label}[{idx}]; only 'text' blocks are supported.",
                    code="unsupported_content_type",
                    style="anthropic",
                )
            text = block.get("text")
            if not isinstance(text, str):
                raise InvalidRequestError(f"{field_label}[{idx}].text must be a string.", style="anthropic")
            parts.append(text)
        return "\n".join(parts) if field_label == "system" else "".join(parts)
    raise InvalidRequestError(
        f"Field '{field_label}' must be a string or a list of text content blocks.",
        style="anthropic",
    )


def _check_finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise InvalidRequestError(f"Field '{name}' must be a finite number.", style="anthropic")
    return float(val)


def translate_anthropic_to_chat(body: Any, settings: Settings) -> tuple[dict[str, Any], list[str]]:
    """Validate an Anthropic Messages request and translate it to a Chat Completions payload."""
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.", style="anthropic")

    unknown = sorted(set(body.keys()) - SUPPORTED_MESSAGE_FIELDS)
    if unknown:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/messages: {', '.join(unknown)}.",
            code="unsupported_field",
            style="anthropic",
        )

    model = validate_model_name(body.get("model"), style="anthropic")
    if not model:
        raise InvalidRequestError("Field 'model' is required.", style="anthropic")

    if "max_tokens" not in body or body["max_tokens"] is None:
        raise InvalidRequestError("Field 'max_tokens' is required.", style="anthropic")
    max_tokens = body["max_tokens"]
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise InvalidRequestError("Field 'max_tokens' must be a positive integer.", style="anthropic")

    stream = body.get("stream")
    if stream is not None:
        if not isinstance(stream, bool):
            raise InvalidRequestError("Field 'stream' must be a boolean.", style="anthropic")
        if stream:
            raise InvalidRequestError(
                "Streaming is not supported on /v1/messages.",
                code="unsupported_parameter",
                style="anthropic",
            )

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise InvalidRequestError("Field 'messages' must be a non-empty array.", style="anthropic")

    adaptations: list[str] = []
    chat_messages: list[dict[str, Any]] = []

    if "system" in body and body["system"] is not None:
        sys_text = _extract_text_content(body["system"], "system", allow_empty=True)
        if sys_text:
            chat_messages.append({"role": "system", "content": sys_text})

    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise InvalidRequestError(f"messages[{idx}] must be an object.", style="anthropic")
        role = msg.get("role")
        if role not in ("user", "assistant"):
            raise InvalidRequestError(
                f"messages[{idx}].role must be 'user' or 'assistant', got {role!r}.",
                style="anthropic",
            )
        text = _extract_text_content(msg.get("content"), f"messages[{idx}].content", allow_empty=True)
        chat_messages.append({"role": role, "content": text})

    chat_payload: dict[str, Any] = {
        "model": model,
        "messages": chat_messages,
        "max_tokens": max_tokens,
        "stream": False,
    }

    if "temperature" in body and body["temperature"] is not None:
        chat_payload["temperature"] = _check_finite_number(body["temperature"], "temperature")
    if "top_p" in body and body["top_p"] is not None:
        chat_payload["top_p"] = _check_finite_number(body["top_p"], "top_p")

    if "stop_sequences" in body and body["stop_sequences"] is not None:
        stops = body["stop_sequences"]
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise InvalidRequestError("Field 'stop_sequences' must be an array of strings.", style="anthropic")
        if stops:
            chat_payload["stop"] = stops
            adaptations.append("stop_sequences->stop")

    if "thinking" in body and body["thinking"] is not None:
        if not isinstance(body["thinking"], dict):
            raise InvalidRequestError("Field 'thinking' must be an object.", style="anthropic")
        adaptations.append("dropped:thinking")

    if "metadata" in body and body["metadata"] is not None:
        if not isinstance(body["metadata"], dict):
            raise InvalidRequestError("Field 'metadata' must be an object.", style="anthropic")
        adaptations.append("dropped:metadata")

    if "output_config" in body and body["output_config"] is not None:
        oc = body["output_config"]
        if not isinstance(oc, dict):
            raise InvalidRequestError("Field 'output_config' must be an object.", style="anthropic")
        unknown_oc = sorted(set(oc.keys()) - {"effort", "format"})
        if unknown_oc:
            raise InvalidRequestError(
                f"Unsupported output_config field(s): {', '.join(unknown_oc)}.",
                code="unsupported_field",
                style="anthropic",
            )
        effort = oc.get("effort")
        if effort is not None:
            if not isinstance(effort, str) or not effort.strip():
                raise InvalidRequestError("output_config.effort must be a non-empty string.", style="anthropic")
            effort_norm = effort.strip().lower()
            if effort_norm in _EFFORT_LEVELS and settings.llm_forward_reasoning_effort:
                chat_payload["reasoning_effort"] = effort_norm
                adaptations.append("output_config.effort->reasoning_effort")
            else:
                adaptations.append("dropped:output_config.effort")

        fmt = oc.get("format")
        if fmt is not None:
            if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
                raise InvalidRequestError(
                    "output_config.format must be an object with type 'json_schema' and object 'schema'.",
                    style="anthropic",
                )
            try:
                compile_offline_schema_validator(fmt["schema"])
            except GatewayError as exc:
                exc.style = "anthropic"
                raise
            chat_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "anthropic_output",
                    "strict": True,
                    "schema": fmt["schema"],
                },
            }
            adaptations.append("output_config.format->response_format")

    return chat_payload, adaptations


def _map_stop_reason(finish_reason: Any) -> str:
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "content_filter":
        return "refusal"
    return "end_turn"


def _chat_result_to_anthropic_message(chat_result: dict[str, Any], fallback_model: str) -> dict[str, Any]:
    """Convert a cleaned OpenAI chat completion response to an Anthropic Message payload."""
    choice0 = (chat_result.get("choices") or [{}])[0]
    message = choice0.get("message") or {}
    content_text = message.get("content")
    text = content_text if isinstance(content_text, str) else ""
    usage = chat_result.get("usage") if isinstance(chat_result.get("usage"), dict) else {}
    input_tokens = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else 0
    output_tokens = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else 0
    model = str(chat_result.get("model") or fallback_model or "")

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": _map_stop_reason(choice0.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }


@router.post("/v1/messages")
async def create_message(request: Request) -> JSONResponse:
    """Serve non-streaming Anthropic Messages calls via the configured local chat engine."""
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: ChatEngine = registry.require_ready("chat", style="anthropic")
    deadline_s = effective_deadline(settings.chat_deadline_s, request, style="anthropic")

    raw_body = await read_json_body(request, style="anthropic")
    chat_payload, pre_adaptations = translate_anthropic_to_chat(raw_body, settings)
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
        exc.style = "anthropic"
        outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
        call_logger.record(
            job="anthropic_messages",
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
            job="anthropic_messages",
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
            style="anthropic",
        ) from exc

    msg_obj = _chat_result_to_anthropic_message(chat_result, str(resolution.get("resolved_model") or ""))
    all_adaptations = [*pre_adaptations, *chat_adaptations]
    headers: dict[str, str] = {}
    if all_adaptations:
        headers["X-Gateway-Adapted-Params"] = ",".join(all_adaptations)

    usage = msg_obj["usage"]
    call_logger.record(
        job="anthropic_messages",
        engine=engine.engine_label,
        model=msg_obj["model"],
        requested_model=requested_model or None,
        aliased=bool(resolution.get("aliased")),
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={
            "input_chars": input_chars,
            "retries": retries,
            "stream": False,
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
        },
    )
    mark_call_logged(request)
    return JSONResponse(msg_obj, status_code=200, headers=headers)
