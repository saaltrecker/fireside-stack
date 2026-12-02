"""Documented subset of the OpenAI Responses API: POST /v1/responses.

Translates supported Responses requests to the chat completions pipeline so they
share deadlines, disconnect cancellation, reasoning stripping, and empty-output
error handling. Non-streaming requests also share offline JSON-schema validation
with one retry and tool-call validation with one retry; streaming requests emit
Responses SSE events (including streamed function calls and ``response.incomplete``
when truncated by ``max_output_tokens``) without retry.

Supported top-level fields:
  model, input, instructions, tools (type="function" only), tool_choice,
  text (format.type in {"text", "json_schema"}), temperature, top_p,
  max_output_tokens, stream.

Any other field or unsupported tool/content/format type returns HTTP 400.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import require_auth
from gateway.config import Settings
from gateway.engines.base import ChatEngine
from gateway.errors import (
    DeadlineExceededError,
    GatewayError,
    InvalidRequestError,
    UpstreamResponseError,
)
from gateway.logging import CallLogger
from gateway.routes.chat import (
    STREAM_DISCONNECTED,
    STREAM_END,
    ReasoningStreamFilter,
    _anext_chunk,
    _process_stream_chunk,
    _safe_aclose,
    adapt_chat_payload,
    compile_offline_schema_validator,
    execute_chat_completion,
    extract_stream_error,
    next_pumped_chunk,
    resolve_chat_model,
    start_stream_pump,
)
from gateway.runtime import (
    EngineRegistry,
    _watch_disconnect,
    cancel_tasks_bounded,
    effective_deadline,
    mark_call_logged,
    read_json_body,
    run_with_deadline,
    validate_model_name,
)

router = APIRouter(dependencies=[Depends(require_auth)])

SUPPORTED_RESPONSE_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "input",
        "instructions",
        "tools",
        "tool_choice",
        "text",
        "temperature",
        "top_p",
        "max_output_tokens",
        "stream",
    }
)


def _extract_message_text(content: Any, idx: int) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p_idx, part in enumerate(content):
            if not isinstance(part, dict):
                raise InvalidRequestError(f"input[{idx}].content[{p_idx}] must be an object.")
            ptype = part.get("type")
            if ptype not in ("input_text", "output_text", "text"):
                raise InvalidRequestError(
                    f"Unsupported content part type {ptype!r} in input[{idx}].content[{p_idx}]; "
                    "only 'input_text', 'output_text', and 'text' are supported."
                )
            text_val = part.get("text")
            if not isinstance(text_val, str):
                raise InvalidRequestError(f"input[{idx}].content[{p_idx}].text must be a string.")
            parts.append(text_val)
        return "".join(parts)
    raise InvalidRequestError(f"input[{idx}].content must be a string or list of text content parts.")


def translate_responses_to_chat(body: Any) -> tuple[dict[str, Any], bool, list[str]]:
    """Validate a Responses API request and translate it to a Chat Completions payload."""
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.")

    unknown = sorted(set(body.keys()) - SUPPORTED_RESPONSE_FIELDS)
    if unknown:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/responses: {', '.join(unknown)}.",
            code="unsupported_field",
        )

    if "input" not in body or body["input"] is None:
        raise InvalidRequestError("Field 'input' is required.")

    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            raise InvalidRequestError("Field 'instructions' must be a string.")
        if instructions:
            messages.append({"role": "system", "content": instructions})

    inp = body["input"]
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        if not inp:
            raise InvalidRequestError("Field 'input' list must not be empty.")
        for idx, item in enumerate(inp):
            if not isinstance(item, dict):
                raise InvalidRequestError(f"input[{idx}] must be an object.")
            item_type = item.get("type")
            if item_type == "function_call":
                call_id = item.get("call_id")
                name = item.get("name")
                arguments = item.get("arguments")
                if not all(isinstance(v, str) and v for v in (call_id, name)) or not isinstance(arguments, str):
                    raise InvalidRequestError(
                        f"input[{idx}] of type 'function_call' requires string call_id, name, and arguments."
                    )
                tc_obj = {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
                if (
                    messages
                    and messages[-1].get("role") == "assistant"
                    and messages[-1].get("content") is None
                    and isinstance(messages[-1].get("tool_calls"), list)
                ):
                    messages[-1]["tool_calls"].append(tc_obj)
                else:
                    messages.append({"role": "assistant", "content": None, "tool_calls": [tc_obj]})
            elif item_type == "function_call_output":
                call_id = item.get("call_id")
                output = item.get("output")
                if not isinstance(call_id, str) or not call_id or not isinstance(output, str):
                    raise InvalidRequestError(
                        f"input[{idx}] of type 'function_call_output' requires string call_id and output."
                    )
                messages.append({"role": "tool", "tool_call_id": call_id, "content": output})
            elif item_type in (None, "message"):
                role = item.get("role")
                if role not in ("user", "assistant", "system", "developer"):
                    raise InvalidRequestError(
                        f"input[{idx}].role must be one of user, assistant, system, developer."
                    )
                text_content = _extract_message_text(item.get("content"), idx)
                messages.append({"role": role, "content": text_content})
            else:
                raise InvalidRequestError(
                    f"Unsupported input item type {item_type!r} at input[{idx}].",
                    code="unsupported_input_type",
                )
    else:
        raise InvalidRequestError("Field 'input' must be a string or a list of message/tool items.")

    chat_payload: dict[str, Any] = {"messages": messages}

    if "model" in body and body["model"] is not None:
        chat_payload["model"] = validate_model_name(body["model"])

    declared_names: set[str] = set()
    if "tools" in body and body["tools"] is not None:
        if not isinstance(body["tools"], list):
            raise InvalidRequestError("Field 'tools' must be an array.")
        chat_tools: list[dict[str, Any]] = []
        for idx, tool in enumerate(body["tools"]):
            if not isinstance(tool, dict):
                raise InvalidRequestError(f"tools[{idx}] must be an object.")
            ttype = tool.get("type")
            if ttype != "function":
                raise InvalidRequestError(
                    f"Unsupported tool type {ttype!r} at tools[{idx}]; only type 'function' is supported.",
                    code="unsupported_tool_type",
                )
            allowed_tool_keys = {"type", "name", "description", "parameters", "strict"}
            extra_keys = sorted(set(tool.keys()) - allowed_tool_keys)
            if extra_keys:
                raise InvalidRequestError(f"Unsupported key(s) in tools[{idx}]: {', '.join(extra_keys)}.")
            name = tool.get("name")
            if not isinstance(name, str) or not name.strip():
                raise InvalidRequestError(f"tools[{idx}].name must be a non-empty string.")
            declared_names.add(name)
            fn_def: dict[str, Any] = {"name": name}
            if "description" in tool and tool["description"] is not None:
                fn_def["description"] = tool["description"]
            if "parameters" in tool and tool["parameters"] is not None:
                if not isinstance(tool["parameters"], dict):
                    raise InvalidRequestError(f"tools[{idx}].parameters must be a JSON Schema object.")
                fn_def["parameters"] = tool["parameters"]
            if "strict" in tool and tool["strict"] is not None:
                fn_def["strict"] = bool(tool["strict"])
            chat_tools.append({"type": "function", "function": fn_def})
        chat_payload["tools"] = chat_tools

    if "tool_choice" in body and body["tool_choice"] is not None:
        tc = body["tool_choice"]
        if isinstance(tc, str):
            if tc not in ("auto", "none", "required"):
                raise InvalidRequestError(f"Unsupported tool_choice {tc!r}.")
            chat_payload["tool_choice"] = tc
        elif isinstance(tc, dict):
            if tc.get("type") != "function" or not isinstance(tc.get("name"), str) or not tc["name"].strip():
                raise InvalidRequestError(
                    "Object tool_choice must have type 'function' and a non-empty string 'name'."
                )
            if tc["name"] not in declared_names:
                raise InvalidRequestError(
                    f"tool_choice names undeclared function {tc['name']!r}.",
                    code="undeclared_tool_choice",
                )
            chat_payload["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        else:
            raise InvalidRequestError("Field 'tool_choice' must be a string or function selector object.")

    if "text" in body and body["text"] is not None:
        text_cfg = body["text"]
        if not isinstance(text_cfg, dict):
            raise InvalidRequestError("Field 'text' must be an object.")
        extra_text_keys = sorted(set(text_cfg.keys()) - {"format"})
        if extra_text_keys:
            raise InvalidRequestError(f"Unsupported key(s) in 'text': {', '.join(extra_text_keys)}.")
        fmt = text_cfg.get("format")
        if fmt is not None:
            if not isinstance(fmt, dict) or not isinstance(fmt.get("type"), str):
                raise InvalidRequestError("Field 'text.format' must be an object with a string 'type'.")
            if fmt["type"] == "text":
                chat_payload["response_format"] = {"type": "text"}
            elif fmt["type"] == "json_schema":
                allowed_fmt_keys = {"type", "name", "schema", "strict", "description"}
                extra_fmt = sorted(set(fmt.keys()) - allowed_fmt_keys)
                if extra_fmt:
                    raise InvalidRequestError(f"Unsupported key(s) in 'text.format': {', '.join(extra_fmt)}.")
                if not isinstance(fmt.get("name"), str) or not fmt["name"].strip():
                    raise InvalidRequestError("text.format.name must be a non-empty string for json_schema.")
                if not isinstance(fmt.get("schema"), dict):
                    raise InvalidRequestError("text.format.schema must be a JSON Schema object.")
                compile_offline_schema_validator(fmt["schema"])
                js_block: dict[str, Any] = {"name": fmt["name"], "schema": fmt["schema"]}
                if "strict" in fmt and fmt["strict"] is not None:
                    js_block["strict"] = bool(fmt["strict"])
                if "description" in fmt and fmt["description"] is not None:
                    js_block["description"] = str(fmt["description"])
                chat_payload["response_format"] = {"type": "json_schema", "json_schema": js_block}
            else:
                raise InvalidRequestError(
                    f"Unsupported text.format.type {fmt['type']!r}; only 'text' and 'json_schema' are supported.",
                    code="unsupported_format",
                )

    for num_field in ("temperature", "top_p"):
        if num_field in body and body[num_field] is not None:
            val = body[num_field]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise InvalidRequestError(f"Field '{num_field}' must be a number.")
            chat_payload[num_field] = float(val)

    pre_adaptations: list[str] = []
    if "max_output_tokens" in body and body["max_output_tokens"] is not None:
        mot = body["max_output_tokens"]
        if isinstance(mot, bool) or not isinstance(mot, int) or mot <= 0:
            raise InvalidRequestError("Field 'max_output_tokens' must be a positive integer.")
        chat_payload["max_tokens"] = mot
        pre_adaptations.append("max_output_tokens->max_tokens")

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise InvalidRequestError("Field 'stream' must be a boolean.")
    chat_payload["stream"] = stream

    return chat_payload, stream, pre_adaptations


def _chat_usage_to_responses(usage: Any) -> dict[str, int] | None:
    if not isinstance(usage, dict):
        return None
    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")
    tot_tok = usage.get("total_tokens")
    if not any(isinstance(v, int) for v in (in_tok, out_tok, tot_tok)):
        return None
    i_val = in_tok if isinstance(in_tok, int) else 0
    o_val = out_tok if isinstance(out_tok, int) else 0
    t_val = tot_tok if isinstance(tot_tok, int) else (i_val + o_val)
    return {"input_tokens": i_val, "output_tokens": o_val, "total_tokens": t_val}


def _chat_result_to_response_object(chat_result: dict[str, Any]) -> dict[str, Any]:
    resp_id = f"resp_{uuid.uuid4().hex[:16]}"
    created_at = int(chat_result.get("created") or time.time())
    model = str(chat_result.get("model") or "")
    choice0 = chat_result["choices"][0]
    finish_reason = choice0.get("finish_reason")
    is_incomplete = finish_reason == "length"
    item_status = "incomplete" if is_incomplete else "completed"
    msg = choice0["message"]
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []

    output: list[dict[str, Any]] = []
    if content:
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": item_status,
                "role": "assistant",
                "content": [{"type": "output_text", "text": content, "annotations": []}],
            }
        )
    for tc in tool_calls:
        fn = tc.get("function") or {}
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": item_status,
                "call_id": tc.get("id", ""),
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", "{}"),
            }
        )

    out_obj: dict[str, Any] = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "incomplete" if is_incomplete else "completed",
        "model": model,
        "output": output,
        "output_text": content,
    }
    if is_incomplete:
        out_obj["incomplete_details"] = {"reason": "max_output_tokens"}
    usage = _chat_usage_to_responses(chat_result.get("usage"))
    if usage is not None:
        out_obj["usage"] = usage
    return out_obj


@dataclass
class _StreamToolCall:
    item_id: str
    output_index: int
    call_id: str = ""
    name: str = ""
    arg_parts: list[str] = field(default_factory=list)
    added_emitted: bool = False


@router.post("/v1/responses")
async def create_response(request: Request) -> Any:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: ChatEngine = registry.require_ready("chat")
    deadline_s = effective_deadline(settings.chat_deadline_s, request)

    raw_body = await read_json_body(request)
    chat_payload, is_stream, pre_adaptations = translate_responses_to_chat(raw_body)
    input_chars = sum(len(str(m.get("content", ""))) for m in chat_payload["messages"])
    tool_count = len(chat_payload.get("tools") or [])
    requested_model = validate_model_name(chat_payload.get("model"))

    if not is_stream:
        resolution: dict[str, Any] = {
            "requested_model": requested_model,
            "resolved_model": "",
            "aliased": bool(requested_model and requested_model in settings.llm_model_aliases),
        }
        try:
            chat_result, adaptations, retries = await execute_chat_completion(
                engine=engine,
                body=chat_payload,
                settings=settings,
                deadline_s=deadline_s,
                request=request,
                resolution_out=resolution,
            )
        except GatewayError as exc:
            outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
            call_logger.record(
                job="responses",
                engine=engine.engine_label,
                model=str(resolution.get("resolved_model") or "") or None,
                requested_model=requested_model or None,
                aliased=bool(resolution.get("aliased")),
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome=outcome,
                status_code=exc.status_code,
                sizes={"input_chars": input_chars, "tools": tool_count, "stream": False},
                error_code=exc.code,
            )
            mark_call_logged(request)
            raise
        except Exception as exc:
            call_logger.record(
                job="responses",
                engine=engine.engine_label,
                model=str(resolution.get("resolved_model") or "") or None,
                requested_model=requested_model or None,
                aliased=bool(resolution.get("aliased")),
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome="error",
                status_code=502,
                sizes={"input_chars": input_chars, "tools": tool_count, "stream": False},
                error_code="engine_error",
            )
            mark_call_logged(request)
            raise UpstreamResponseError(f"Chat engine failed ({type(exc).__name__}).", code="engine_error") from exc

        resp_obj = _chat_result_to_response_object(chat_result)
        all_adaptations = [*pre_adaptations, *adaptations]
        headers: dict[str, str] = {}
        if all_adaptations:
            headers["X-Gateway-Adapted-Params"] = ",".join(all_adaptations)
        resp = JSONResponse(resp_obj, status_code=200, headers=headers)

        usage = resp_obj.get("usage") or {}
        call_logger.record(
            job="responses",
            engine=engine.engine_label,
            model=resp_obj["model"],
            requested_model=requested_model or None,
            aliased=bool(resolution.get("aliased")),
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="ok",
            status_code=200,
            sizes={
                "input_chars": input_chars,
                "tools": tool_count,
                "retries": retries,
                "stream": False,
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            },
        )
        mark_call_logged(request)
        return resp

    # Streaming Responses API translated from chat completion chunks.
    deadline_at = time.monotonic() + deadline_s

    def _remaining() -> float:
        rem = deadline_at - time.monotonic()
        if rem <= 0:
            raise DeadlineExceededError("responses", deadline_s)
        return rem

    resolved_model = ""
    aliased = bool(requested_model and requested_model in settings.llm_model_aliases)
    try:
        resolved_model, aliased = await run_with_deadline(
            resolve_chat_model(engine, settings, requested_model, timeout_s=_remaining()),
            deadline_s=_remaining(),
            job="responses",
            request=request,
        )
        adapted, adaptations = adapt_chat_payload(chat_payload, settings, resolved_model)
        adapted["stream"] = True

        stream_iter = engine.stream(adapted, timeout_s=_remaining())
        try:
            first_chunk = await run_with_deadline(
                _anext_chunk(stream_iter),
                deadline_s=_remaining(),
                job="responses",
                request=request,
            )
        except StopAsyncIteration as exc:
            await _safe_aclose(stream_iter)
            raise UpstreamResponseError(
                "Upstream stream closed without emitting any chunk.",
                status_code=502,
                code="empty_completion",
            ) from exc
        except BaseException:
            await _safe_aclose(stream_iter)
            raise

        first_err = extract_stream_error(first_chunk)
        if first_err is not None:
            await _safe_aclose(stream_iter)
            _, err_msg = first_err
            raise UpstreamResponseError(err_msg, status_code=502, code="upstream_stream_error")
    except GatewayError as exc:
        outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
        call_logger.record(
            job="responses",
            engine=engine.engine_label,
            model=resolved_model or None,
            requested_model=requested_model or None,
            aliased=aliased,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"input_chars": input_chars, "tools": tool_count, "stream": True},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="responses",
            engine=engine.engine_label,
            model=resolved_model or None,
            requested_model=requested_model or None,
            aliased=aliased,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={"input_chars": input_chars, "tools": tool_count, "stream": True},
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(f"Chat engine failed ({type(exc).__name__}).", code="engine_error") from exc

    all_adaptations = [*pre_adaptations, *adaptations]
    headers = {}
    if all_adaptations:
        headers["X-Gateway-Adapted-Params"] = ",".join(all_adaptations)

    async def _responses_sse() -> Any:
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        created_at = int(time.time())
        filt = ReasoningStreamFilter()
        text_parts: list[str] = []
        last_usage: dict[str, int] | None = None
        last_finish_reason: str | None = None
        next_output_index = 0
        msg_output_index: int | None = None
        tool_calls_by_idx: dict[int, _StreamToolCall] = {}
        seq = 0
        outcome = "ok"
        status_code = 200
        error_code: str | None = None
        stream_finished = False
        chunk_queue, pump_task = start_stream_pump(stream_iter)
        disconnect_task: asyncio.Task[bool] | None = asyncio.create_task(_watch_disconnect(request))

        def _sse_event(event_name: str, payload: dict[str, Any]) -> str:
            nonlocal seq
            out = {"sequence_number": seq, **payload}
            seq += 1
            return f"event: {event_name}\ndata: {json.dumps(out, ensure_ascii=True)}\n\n"

        base_resp: dict[str, Any] = {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "model": resolved_model,
            "output": [],
        }

        def _emit_text(delta_text: str) -> list[str]:
            nonlocal msg_output_index, next_output_index
            events: list[str] = []
            if msg_output_index is None:
                msg_output_index = next_output_index
                next_output_index += 1
                events.append(
                    _sse_event(
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": msg_output_index,
                            "item": {
                                "id": msg_id,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            },
                        },
                    )
                )
                events.append(
                    _sse_event(
                        "response.content_part.added",
                        {
                            "type": "response.content_part.added",
                            "item_id": msg_id,
                            "output_index": msg_output_index,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        },
                    )
                )
            text_parts.append(delta_text)
            events.append(
                _sse_event(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": msg_id,
                        "output_index": msg_output_index,
                        "content_index": 0,
                        "delta": delta_text,
                    },
                )
            )
            return events

        def _emit_tool_deltas(raw_tcs: list[Any]) -> list[str]:
            nonlocal next_output_index
            events: list[str] = []
            for pos, tc_delta in enumerate(raw_tcs):
                if not isinstance(tc_delta, dict):
                    continue
                tc_idx = tc_delta.get("index")
                key = tc_idx if isinstance(tc_idx, int) else pos
                state = tool_calls_by_idx.get(key)
                if state is None:
                    state = _StreamToolCall(
                        item_id=f"fc_{uuid.uuid4().hex[:12]}",
                        output_index=next_output_index,
                    )
                    next_output_index += 1
                    tool_calls_by_idx[key] = state
                if isinstance(tc_delta.get("id"), str) and tc_delta["id"]:
                    state.call_id = tc_delta["id"]
                fn = tc_delta.get("function")
                if isinstance(fn, dict):
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        state.name += fn["name"]
                    if not state.added_emitted and state.name:
                        state.added_emitted = True
                        if not state.call_id:
                            state.call_id = f"call_{uuid.uuid4().hex[:12]}"
                        events.append(
                            _sse_event(
                                "response.output_item.added",
                                {
                                    "type": "response.output_item.added",
                                    "output_index": state.output_index,
                                    "item": {
                                        "id": state.item_id,
                                        "type": "function_call",
                                        "status": "in_progress",
                                        "call_id": state.call_id,
                                        "name": state.name,
                                        "arguments": "",
                                    },
                                },
                            )
                        )
                    args_delta = fn.get("arguments")
                    if isinstance(args_delta, str) and args_delta:
                        if not state.added_emitted:
                            state.added_emitted = True
                            if not state.call_id:
                                state.call_id = f"call_{uuid.uuid4().hex[:12]}"
                            events.append(
                                _sse_event(
                                    "response.output_item.added",
                                    {
                                        "type": "response.output_item.added",
                                        "output_index": state.output_index,
                                        "item": {
                                            "id": state.item_id,
                                            "type": "function_call",
                                            "status": "in_progress",
                                            "call_id": state.call_id,
                                            "name": state.name,
                                            "arguments": "",
                                        },
                                    },
                                )
                            )
                        state.arg_parts.append(args_delta)
                        events.append(
                            _sse_event(
                                "response.function_call_arguments.delta",
                                {
                                    "type": "response.function_call_arguments.delta",
                                    "item_id": state.item_id,
                                    "output_index": state.output_index,
                                    "delta": args_delta,
                                },
                            )
                        )
            return events

        try:
            yield _sse_event("response.created", {"type": "response.created", "response": dict(base_resp)})
            yield _sse_event("response.in_progress", {"type": "response.in_progress", "response": dict(base_resp)})

            pending_chunk: dict[str, Any] | None = first_chunk
            while True:
                if pending_chunk is not None:
                    raw_chunk = pending_chunk
                    pending_chunk = None
                else:
                    rem = deadline_at - time.monotonic()
                    if rem <= 0:
                        outcome = "timeout"
                        status_code = 504
                        error_code = "deadline_exceeded"
                        failed = {
                            **base_resp,
                            "status": "failed",
                            "error": {
                                "code": "deadline_exceeded",
                                "message": f"Stream exceeded deadline of {deadline_s:.1f}s.",
                            },
                        }
                        yield _sse_event("response.failed", {"type": "response.failed", "response": failed})
                        stream_finished = True
                        return
                    try:
                        raw_chunk, pump_exc = await next_pumped_chunk(
                            chunk_queue,
                            rem,
                            pump_task=pump_task,
                            disconnect_task=disconnect_task,
                        )
                    except asyncio.TimeoutError:
                        outcome = "timeout"
                        status_code = 504
                        error_code = "deadline_exceeded"
                        failed = {
                            **base_resp,
                            "status": "failed",
                            "error": {
                                "code": "deadline_exceeded",
                                "message": f"Stream exceeded deadline of {deadline_s:.1f}s.",
                            },
                        }
                        yield _sse_event("response.failed", {"type": "response.failed", "response": failed})
                        stream_finished = True
                        return
                    if raw_chunk is STREAM_DISCONNECTED:
                        outcome = "cancelled"
                        status_code = 499
                        error_code = "client_disconnected"
                        stream_finished = True
                        return
                    if pump_exc is not None:
                        raise pump_exc
                    if raw_chunk is STREAM_END:
                        break

                chunk_err = extract_stream_error(raw_chunk)
                if chunk_err is not None:
                    _, err_msg = chunk_err
                    outcome = "error"
                    status_code = 502
                    error_code = "upstream_stream_error"
                    failed = {
                        **base_resp,
                        "status": "failed",
                        "error": {"code": "upstream_stream_error", "message": err_msg},
                    }
                    yield _sse_event("response.failed", {"type": "response.failed", "response": failed})
                    stream_finished = True
                    return

                maybe_usage = _chat_usage_to_responses(raw_chunk.get("usage"))
                if maybe_usage is not None:
                    last_usage = maybe_usage

                cleaned, _ = _process_stream_chunk(raw_chunk, filt)
                choices = cleaned.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    fr = choices[0].get("finish_reason")
                    if isinstance(fr, str) and fr:
                        last_finish_reason = fr
                    delta = choices[0].get("delta") or {}
                    text_delta = delta.get("content")
                    if isinstance(text_delta, str) and text_delta:
                        for ev in _emit_text(text_delta):
                            yield ev
                    tc_deltas = delta.get("tool_calls")
                    if isinstance(tc_deltas, list) and tc_deltas:
                        for ev in _emit_tool_deltas(tc_deltas):
                            yield ev

            rem_vis, _ = filt.flush()
            if rem_vis:
                for ev in _emit_text(rem_vis):
                    yield ev

            full_text = "".join(text_parts)
            ordered_tcs = sorted(tool_calls_by_idx.values(), key=lambda tc: tc.output_index)
            if not full_text.strip() and not ordered_tcs:
                outcome = "error"
                status_code = 502
                error_code = "empty_completion"
                failed = {
                    **base_resp,
                    "status": "failed",
                    "error": {
                        "code": "empty_completion",
                        "message": "Model returned an empty stream (reasoning only or no visible text).",
                    },
                }
                yield _sse_event("response.failed", {"type": "response.failed", "response": failed})
                stream_finished = True
                return

            is_incomplete = last_finish_reason == "length"
            final_item_status = "incomplete" if is_incomplete else "completed"
            output_items: list[tuple[int, dict[str, Any]]] = []

            if msg_output_index is not None:
                done_part = {"type": "output_text", "text": full_text, "annotations": []}
                done_item = {
                    "id": msg_id,
                    "type": "message",
                    "status": final_item_status,
                    "role": "assistant",
                    "content": [done_part],
                }
                yield _sse_event(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": msg_id,
                        "output_index": msg_output_index,
                        "content_index": 0,
                        "text": full_text,
                    },
                )
                yield _sse_event(
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": msg_id,
                        "output_index": msg_output_index,
                        "content_index": 0,
                        "part": done_part,
                    },
                )
                yield _sse_event(
                    "response.output_item.done",
                    {"type": "response.output_item.done", "output_index": msg_output_index, "item": done_item},
                )
                output_items.append((msg_output_index, done_item))

            for tc in ordered_tcs:
                if not tc.call_id:
                    tc.call_id = f"call_{uuid.uuid4().hex[:12]}"
                full_args = "".join(tc.arg_parts)
                if not tc.added_emitted:
                    tc.added_emitted = True
                    yield _sse_event(
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": tc.output_index,
                            "item": {
                                "id": tc.item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": tc.call_id,
                                "name": tc.name,
                                "arguments": "",
                            },
                        },
                    )
                yield _sse_event(
                    "response.function_call_arguments.done",
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": tc.item_id,
                        "output_index": tc.output_index,
                        "name": tc.name,
                        "arguments": full_args,
                    },
                )
                done_fc = {
                    "id": tc.item_id,
                    "type": "function_call",
                    "status": final_item_status,
                    "call_id": tc.call_id,
                    "name": tc.name,
                    "arguments": full_args,
                }
                yield _sse_event(
                    "response.output_item.done",
                    {"type": "response.output_item.done", "output_index": tc.output_index, "item": done_fc},
                )
                output_items.append((tc.output_index, done_fc))

            output_items.sort(key=lambda pair: pair[0])
            final_resp: dict[str, Any] = {
                **base_resp,
                "status": "incomplete" if is_incomplete else "completed",
                "output": [item for _, item in output_items],
                "output_text": full_text,
            }
            if is_incomplete:
                final_resp["incomplete_details"] = {"reason": "max_output_tokens"}
            if last_usage is not None:
                final_resp["usage"] = last_usage

            final_event = "response.incomplete" if is_incomplete else "response.completed"
            yield _sse_event(final_event, {"type": final_event, "response": final_resp})
            stream_finished = True
        except GeneratorExit:
            if not stream_finished and outcome == "ok":
                outcome = "cancelled"
                status_code = 499
                error_code = "client_disconnected"
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            status_code = 499
            error_code = "client_disconnected"
            raise
        except GatewayError as exc:
            outcome = "timeout" if exc.status_code == 504 else "error"
            status_code = exc.status_code
            error_code = exc.code
            failed = {
                **base_resp,
                "status": "failed",
                "error": {"code": exc.code, "message": exc.message},
            }
            yield _sse_event("response.failed", {"type": "response.failed", "response": failed})
            stream_finished = True
        except Exception as exc:
            outcome = "error"
            status_code = 502
            error_code = "engine_error"
            failed = {
                **base_resp,
                "status": "failed",
                "error": {"code": "engine_error", "message": f"Upstream stream failed ({type(exc).__name__})."},
            }
            yield _sse_event("response.failed", {"type": "response.failed", "response": failed})
            stream_finished = True
        finally:
            bg_tasks: list[asyncio.Task[Any]] = [pump_task]
            if disconnect_task is not None:
                bg_tasks.append(disconnect_task)
            for t in bg_tasks:
                if not t.done():
                    t.cancel()
            call_logger.record(
                job="responses",
                engine=engine.engine_label,
                model=resolved_model,
                requested_model=requested_model or None,
                aliased=aliased,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome=outcome,
                status_code=status_code,
                sizes={"input_chars": input_chars, "tools": tool_count, "stream": True},
                error_code=error_code,
            )
            try:
                await cancel_tasks_bounded(bg_tasks, timeout_s=0.5)
            except (asyncio.CancelledError, GeneratorExit):
                pass

    try:
        resp = StreamingResponse(_responses_sse(), media_type="text/event-stream", headers=headers)
    except Exception:
        await _safe_aclose(stream_iter)
        raise
    mark_call_logged(request)
    return resp
