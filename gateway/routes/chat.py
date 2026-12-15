"""Language model interface: POST /v1/chat/completions and GET /v1/models.

Forwards requests to a ``ChatEngine`` (an upstream OpenAI-compatible server such as
llama-server or LM Studio, or the deterministic fake engine for development).
Enforces per-request deadlines, client-disconnect cancellation propagation,
reasoning stripping from ``content`` (paired and unclosed tags in both streaming
and non-streaming; orphan-closing tags retroactively in non-streaming and tag-only
in streaming), empty-completion rejection, non-streaming JSON-schema validation
(strictly offline; remote ``$ref`` rejected) with one retry, and non-streaming
tool-call validation with one retry. Parameter adaptations are surfaced in
``X-Gateway-Adapted-Params`` and documented in the README.
"""
from __future__ import annotations

import asyncio
import copy
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import require_auth, require_azure_auth
from gateway.config import Settings
from gateway.consul_translation import translate_latest_field
from gateway.engines.base import ChatEngine
from gateway.errors import (
    DeadlineExceededError,
    GatewayError,
    InvalidRequestError,
    NotFoundError,
    UpstreamResponseError,
    UpstreamUnavailableError,
)
from gateway.logging import CallLogger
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
azure_router = APIRouter(dependencies=[Depends(require_azure_auth)])

_AZURE_DEPLOYMENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_AZURE_CHAT_API_VERSIONS = ("2024-10-01-preview", "2024-10-21")

_REASONING_TAGS: tuple[str, ...] = ("think", "thinking", "reasoning", "thought")
_OPEN_TAG_RE = re.compile(r"<\s*(think|thinking|reasoning|thought)\s*>", re.IGNORECASE)
_CLOSE_TAG_RE = re.compile(r"<\s*/\s*(think|thinking|reasoning|thought)\s*>", re.IGNORECASE)
_ANY_REASONING_TAG_RE = re.compile(r"<\s*(/?)\s*(think|thinking|reasoning|thought)\s*>", re.IGNORECASE)

# Cloud-only fields stripped before forwarding to local OpenAI-compatible servers.
DROPPED_CLOUD_FIELDS: tuple[str, ...] = (
    "store",
    "metadata",
    "service_tier",
    "prompt_cache_key",
    "safety_identifier",
    "verbosity",
)

STREAM_END = object()
STREAM_DISCONNECTED = object()


def strip_reasoning(text: str) -> tuple[str, str]:
    """Remove reasoning tag blocks (any case, including unclosed or orphan-closing tags).

    Returns ``(visible_content, extracted_reasoning)``. Non-reasoning HTML/XML tags
    are preserved unchanged.
    """
    if not text or "<" not in text:
        return text, ""

    visible_parts: list[str] = []
    reasoning_parts: list[str] = []
    pos = 0
    in_tag: str | None = None

    for match in _ANY_REASONING_TAG_RE.finditer(text):
        is_close = match.group(1) == "/"
        tag_name = match.group(2).lower()
        start, end = match.span()

        if in_tag is None:
            if not is_close:
                visible_parts.append(text[pos:start])
                in_tag = tag_name
                pos = end
            else:
                # Orphan closing tag (e.g. prompt template injected the opening <think>):
                # treat everything accumulated before this tag as reasoning.
                prior = "".join(visible_parts) + text[pos:start]
                visible_parts.clear()
                if prior:
                    reasoning_parts.append(prior)
                pos = end
        else:
            if is_close and tag_name == in_tag:
                reasoning_parts.append(text[pos:start])
                in_tag = None
                pos = end
            # Any other tag inside an active reasoning block stays part of reasoning.

    tail = text[pos:]
    if in_tag is not None:
        # Unclosed reasoning tag: keep tail out of visible content.
        reasoning_parts.append(tail)
    else:
        visible_parts.append(tail)

    visible = "".join(visible_parts)
    if reasoning_parts:
        # Trim whitespace left behind directly adjacent to removed reasoning blocks.
        visible = visible.strip()
    reasoning = "\n".join(part.strip() for part in reasoning_parts if part.strip())
    return visible, reasoning


class ReasoningStreamFilter:
    """Incremental filter keeping reasoning tag blocks out of streamed ``content`` deltas."""

    def __init__(self) -> None:
        self._in_tag: str | None = None
        self._buf: str = ""
        self._stripped_any: bool = False
        self._emitted_visible: bool = False

    @staticmethod
    def _is_possible_tag_prefix(candidate: str, target_close: str | None) -> bool:
        low = candidate.lower()
        if target_close is not None:
            full = f"</{target_close}>"
            compact = re.sub(r"\s+", "", low)
            return len(candidate) <= len(full) + 4 and full.startswith(compact)
        compact = re.sub(r"\s+", "", low)
        if len(candidate) > 16:
            return False
        for tag in _REASONING_TAGS:
            if f"<{tag}>".startswith(compact) or f"</{tag}>".startswith(compact):
                return True
        return False

    def feed(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        self._buf += chunk
        vis: list[str] = []
        reas: list[str] = []

        while self._buf:
            if self._in_tag is None:
                lt = self._buf.find("<")
                if lt == -1:
                    vis.append(self._buf)
                    self._buf = ""
                    break
                if lt > 0:
                    vis.append(self._buf[:lt])
                    self._buf = self._buf[lt:]
                gt = self._buf.find(">")
                if gt == -1:
                    next_lt = self._buf.find("<", 1)
                    if next_lt != -1:
                        vis.append(self._buf[:next_lt])
                        self._buf = self._buf[next_lt:]
                        continue
                    if self._is_possible_tag_prefix(self._buf, None):
                        break
                    vis.append(self._buf[0])
                    self._buf = self._buf[1:]
                    continue
                next_lt = self._buf.find("<", 1, gt)
                if next_lt != -1:
                    # Another '<' precedes '>', so the prefix before it cannot be a tag.
                    vis.append(self._buf[:next_lt])
                    self._buf = self._buf[next_lt:]
                    continue
                tag = self._buf[: gt + 1]
                m_open = _OPEN_TAG_RE.fullmatch(tag)
                if m_open:
                    self._in_tag = m_open.group(1).lower()
                    self._stripped_any = True
                    self._buf = self._buf[gt + 1 :]
                    continue
                if _CLOSE_TAG_RE.fullmatch(tag):
                    self._stripped_any = True
                    self._buf = self._buf[gt + 1 :]
                    continue
                vis.append(tag)
                self._buf = self._buf[gt + 1 :]
            else:
                lt = self._buf.find("<")
                if lt == -1:
                    reas.append(self._buf)
                    self._buf = ""
                    break
                if lt > 0:
                    reas.append(self._buf[:lt])
                    self._buf = self._buf[lt:]
                gt = self._buf.find(">")
                if gt == -1:
                    next_lt = self._buf.find("<", 1)
                    if next_lt != -1:
                        reas.append(self._buf[:next_lt])
                        self._buf = self._buf[next_lt:]
                        continue
                    if self._is_possible_tag_prefix(self._buf, self._in_tag):
                        break
                    reas.append(self._buf[0])
                    self._buf = self._buf[1:]
                    continue
                next_lt = self._buf.find("<", 1, gt)
                if next_lt != -1:
                    reas.append(self._buf[:next_lt])
                    self._buf = self._buf[next_lt:]
                    continue
                tag = self._buf[: gt + 1]
                m_close = _CLOSE_TAG_RE.fullmatch(tag)
                if m_close and m_close.group(1).lower() == self._in_tag:
                    self._in_tag = None
                    self._buf = self._buf[gt + 1 :]
                    continue
                reas.append(tag)
                self._buf = self._buf[gt + 1 :]

        visible_out = "".join(vis)
        if not self._emitted_visible and self._stripped_any:
            visible_out = visible_out.lstrip()
        if visible_out:
            self._emitted_visible = True
        return visible_out, "".join(reas)

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        if self._in_tag is not None:
            return "", rem
        if not self._emitted_visible and self._stripped_any:
            rem = rem.lstrip()
        if rem:
            self._emitted_visible = True
        return rem, ""


_SCHEMA_DATA_KEYWORDS: frozenset[str] = frozenset({"const", "enum", "default", "examples"})
_SCHEMA_MAP_KEYWORDS: frozenset[str] = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_SCHEMA_REF_KEYWORDS: tuple[str, ...] = ("$ref", "$dynamicRef", "$recursiveRef")


def _inspect_schema_refs(
    node: Any,
    *,
    is_root: bool,
    local_refs: list[str],
    has_nested_id: list[bool],
) -> None:
    """Reject external JSON Schema references and collect local ``#...`` references."""
    if isinstance(node, dict):
        if not is_root and isinstance(node.get("$id"), str):
            has_nested_id[0] = True
        for ref_key in _SCHEMA_REF_KEYWORDS:
            ref_val = node.get(ref_key)
            if isinstance(ref_val, str):
                if not ref_val.startswith("#"):
                    raise InvalidRequestError(
                        f"External JSON schema '{ref_key}' ({ref_val!r}) is not allowed; only local '#...' references are permitted.",
                        code="invalid_json_schema",
                    )
                if ref_key == "$ref":
                    local_refs.append(ref_val)
        for key, val in node.items():
            if key in _SCHEMA_DATA_KEYWORDS:
                continue
            if key in _SCHEMA_MAP_KEYWORDS and isinstance(val, dict):
                for sub in val.values():
                    _inspect_schema_refs(sub, is_root=False, local_refs=local_refs, has_nested_id=has_nested_id)
            else:
                _inspect_schema_refs(val, is_root=False, local_refs=local_refs, has_nested_id=has_nested_id)
    elif isinstance(node, list):
        for item in node:
            _inspect_schema_refs(item, is_root=False, local_refs=local_refs, has_nested_id=has_nested_id)


def _check_no_external_refs(node: Any) -> list[str]:
    """Reject any external/remote JSON Schema reference before compiling or validating."""
    local_refs: list[str] = []
    has_nested_id = [False]
    _inspect_schema_refs(node, is_root=True, local_refs=local_refs, has_nested_id=has_nested_id)
    return [] if has_nested_id[0] else local_refs


def compile_offline_schema_validator(schema: dict[str, Any]) -> Any:
    """Compile a ``jsonschema`` validator that never performs remote ``$ref`` retrieval."""
    local_refs = _check_no_external_refs(schema)
    try:
        import jsonschema
        import referencing
    except ImportError as exc:
        raise UpstreamUnavailableError(
            "JSON schema validation requires the 'jsonschema' and 'referencing' packages, which are not installed.",
            code="jsonschema_unavailable",
        ) from exc

    try:
        validator_cls = jsonschema.validators.validator_for(schema)
        validator_cls.check_schema(schema)
        # Passing an empty referencing.Registry() replaces jsonschema's default
        # _REMOTE_WARNING_REGISTRY so _fail_to_retrieve is used instead of urlopen().
        validator = validator_cls(schema, registry=referencing.Registry())
        resolver = getattr(validator, "_resolver", None)
        if resolver is not None and local_refs:
            for ref in local_refs:
                resolver.lookup(ref)
        return validator
    except jsonschema.SchemaError as exc:
        raise InvalidRequestError(
            f"Invalid JSON schema in response_format: {exc.message}",
            code="invalid_json_schema",
        ) from exc
    except referencing.exceptions.Unresolvable as exc:
        raise InvalidRequestError(
            f"Unresolvable reference in JSON schema: {exc}",
            code="invalid_json_schema",
        ) from exc
    except Exception as exc:
        raise InvalidRequestError(
            f"Invalid JSON schema in response_format: {exc}",
            code="invalid_json_schema",
        ) from exc


def _validate_request_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.")

    validate_model_name(body.get("model"))

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise InvalidRequestError("Field 'messages' must be a non-empty array.")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str) or not msg["role"].strip():
            raise InvalidRequestError(f"messages[{idx}] must be an object with a non-empty string 'role'.")

    if "n" in body and body["n"] is not None:
        n_val = body["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val != 1:
            raise InvalidRequestError(
                "Only n=1 is supported on /v1/chat/completions.",
                code="unsupported_parameter",
            )

    if "max_tokens" in body and "max_completion_tokens" in body:
        if body["max_tokens"] != body["max_completion_tokens"]:
            raise InvalidRequestError(
                "Conflicting 'max_tokens' and 'max_completion_tokens' values; supply only one."
            )

    declared_names: set[str] = set()
    if "tools" in body and body["tools"] is not None:
        tools = body["tools"]
        if not isinstance(tools, list):
            raise InvalidRequestError("Field 'tools' must be an array.")
        for idx, tool in enumerate(tools):
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise InvalidRequestError(f"tools[{idx}] must have type 'function'.")
            fn = tool.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                raise InvalidRequestError(f"tools[{idx}].function.name must be a non-empty string.")
            declared_names.add(fn["name"])

    if "tool_choice" in body and body["tool_choice"] is not None:
        tc = body["tool_choice"]
        if isinstance(tc, str):
            if tc not in ("auto", "none", "required"):
                raise InvalidRequestError(f"Unsupported tool_choice {tc!r}.")
        elif isinstance(tc, dict):
            fn = tc.get("function")
            if tc.get("type") != "function" or not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                raise InvalidRequestError("Object tool_choice must have type 'function' and a non-empty function.name.")
            if fn["name"] not in declared_names:
                raise InvalidRequestError(
                    f"tool_choice names undeclared function {fn['name']!r}.",
                    code="undeclared_tool_choice",
                )
        else:
            raise InvalidRequestError("Field 'tool_choice' must be a string or function selector object.")

    rf = body.get("response_format")
    if rf is not None:
        if not isinstance(rf, dict) or not isinstance(rf.get("type"), str):
            raise InvalidRequestError("Field 'response_format' must be an object with a string 'type'.")
        if rf["type"] == "json_schema":
            js = rf.get("json_schema")
            if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
                raise InvalidRequestError(
                    "response_format with type 'json_schema' must include object 'json_schema.schema'."
                )
            # Validate schema structure and reject remote $ref before calling any engine.
            compile_offline_schema_validator(js["schema"])
        elif rf["type"] not in ("text", "json_object"):
            raise InvalidRequestError(f"Unsupported response_format.type: {rf['type']!r}.")

    if "stream" in body and body["stream"] is not None and not isinstance(body["stream"], bool):
        raise InvalidRequestError("Field 'stream' must be a boolean.")

    return body


def adapt_chat_payload(
    body: dict[str, Any],
    settings: Settings,
    resolved_model: str,
) -> tuple[dict[str, Any], list[str]]:
    """Adapt an OpenAI chat payload for local OpenAI-compatible servers.

    Every change is recorded in the returned list of adaptation tags so callers
    can inspect ``X-Gateway-Adapted-Params`` and no parameter is rewritten silently.
    """
    adapted = copy.deepcopy(body)
    changes: list[str] = []
    if settings.consul_translation and translate_latest_field(adapted):
        changes.append("consul:translation-field")

    requested_model = validate_model_name(adapted.get("model"))
    if resolved_model and requested_model != resolved_model:
        adapted["model"] = resolved_model
        changes.append(f"model:{requested_model or '<empty>'}->{resolved_model}")
    elif resolved_model:
        adapted["model"] = resolved_model

    if "max_completion_tokens" in adapted:
        val = adapted.pop("max_completion_tokens")
        if "max_tokens" not in adapted:
            adapted["max_tokens"] = val
        changes.append("max_completion_tokens->max_tokens")

    dev_rewritten = False
    for msg in adapted.get("messages", []):
        if isinstance(msg, dict) and msg.get("role") == "developer":
            msg["role"] = "system"
            dev_rewritten = True
    if dev_rewritten:
        changes.append("role:developer->system")

    for field_name in DROPPED_CLOUD_FIELDS:
        if field_name in adapted:
            adapted.pop(field_name, None)
            changes.append(f"dropped:{field_name}")

    if "reasoning_effort" in adapted and not settings.llm_forward_reasoning_effort:
        adapted.pop("reasoning_effort", None)
        changes.append("dropped:reasoning_effort")

    return adapted, changes


def _declared_tool_names(body: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for tool in body.get("tools") or []:
        if isinstance(tool, dict) and tool.get("type") == "function":
            fn = tool.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                names.add(fn["name"])
    return names


def _required_tool_name(tool_choice: Any) -> tuple[bool, str | None]:
    if tool_choice == "required":
        return True, None
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return True, fn["name"]
    return False, None


def _validate_tool_calls(
    tool_calls: Any,
    declared_names: set[str],
    tool_choice: Any,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Return ``(normalized_tool_calls, [(tool_call_id, error_message), ...])``."""
    if not isinstance(tool_calls, list):
        return [], [("call_invalid", "Model returned a non-list 'tool_calls' field.")]

    normalized: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []
    _, forced_name = _required_tool_name(tool_choice)
    forbid_tools = tool_choice == "none"

    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            tc_id = f"call_invalid_{idx}"
            normalized.append({"id": tc_id, "type": "function", "function": {"name": "", "arguments": ""}})
            errors.append((tc_id, f"tool_calls[{idx}] must be an object."))
            continue

        tc_copy = copy.deepcopy(tc)
        tc_id = str(tc_copy.get("id") or f"call_retry_{idx}_{uuid.uuid4().hex[:8]}")
        tc_copy["id"] = tc_id
        normalized.append(tc_copy)

        if forbid_tools:
            errors.append((tc_id, "tool_choice is 'none'; do not call any tools."))
            continue

        if tc_copy.get("type") != "function" or not isinstance(tc_copy.get("function"), dict):
            errors.append((tc_id, f"Tool call '{tc_id}' must be of type 'function' with a 'function' object."))
            continue

        fn = tc_copy["function"]
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            errors.append((tc_id, "Tool call is missing a valid function name."))
            continue
        if name not in declared_names:
            allowed_str = ", ".join(sorted(declared_names)) if declared_names else "<none>"
            errors.append((tc_id, f"Undeclared tool '{name}'. Allowed tools: {allowed_str}."))
            continue
        if forced_name is not None and name != forced_name:
            errors.append((tc_id, f"Tool '{name}' called, but tool_choice required '{forced_name}'."))
            continue

        args_raw = fn.get("arguments")
        if not isinstance(args_raw, str):
            errors.append((tc_id, f"Arguments for tool '{name}' must be a JSON string."))
            continue
        try:
            parsed_args = json.loads(args_raw)
        except ValueError as exc:
            errors.append((tc_id, f"Arguments for tool '{name}' are not valid JSON: {exc}."))
            continue
        if not isinstance(parsed_args, dict):
            errors.append((tc_id, f"Arguments for tool '{name}' must decode to a JSON object."))

    return normalized, errors


def _validate_json_schema_content(content: str, schema: dict[str, Any], *, validator: Any = None) -> str | None:
    """Validate JSON string against ``schema`` strictly offline. Returns error message or ``None``."""
    try:
        instance = json.loads(content)
    except ValueError as exc:
        return f"Output is not valid JSON: {exc}"

    compiled = validator if validator is not None else compile_offline_schema_validator(schema)
    try:
        import referencing
    except ImportError:
        referencing = None  # type: ignore[assignment]

    try:
        err = next(compiled.iter_errors(instance), None)
    except Exception as exc:
        if referencing is not None and isinstance(exc, referencing.exceptions.Unresolvable):
            raise InvalidRequestError(
                f"Unresolvable reference in JSON schema: {exc}",
                code="invalid_json_schema",
            ) from exc
        raise InvalidRequestError(
            f"JSON schema validation error: {exc}",
            code="invalid_json_schema",
        ) from exc

    if err is not None:
        path = ".".join(str(p) for p in err.absolute_path)
        loc = f" at '{path}'" if path else ""
        return f"Schema validation failed{loc}: {err.message}"
    return None


def _clean_completion_response(raw: dict[str, Any]) -> tuple[dict[str, Any], str, Any]:
    """Strip reasoning out of ``choices[0].message.content`` and normalize fields."""
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise UpstreamResponseError("Upstream completion did not include a valid choices[0] entry.")

    cleaned = copy.deepcopy(raw)
    choice0 = cleaned["choices"][0]
    message = choice0.get("message")
    if not isinstance(message, dict):
        raise UpstreamResponseError("Upstream completion choices[0].message is not an object.")

    upstream_reasoning_parts: list[str] = []
    rc = message.get("reasoning_content")
    r_alt = message.get("reasoning")
    rc_str = rc.strip() if isinstance(rc, str) and rc.strip() else ""
    r_alt_str = r_alt.strip() if isinstance(r_alt, str) and r_alt.strip() else ""
    if rc_str:
        upstream_reasoning_parts.append(rc_str)
    if r_alt_str and r_alt_str != rc_str:
        upstream_reasoning_parts.append(r_alt_str)
    message.pop("reasoning", None)

    raw_content = message.get("content")
    visible = ""
    if isinstance(raw_content, str):
        visible, tag_reasoning = strip_reasoning(raw_content)
        if tag_reasoning:
            upstream_reasoning_parts.append(tag_reasoning)
    elif raw_content is not None:
        raise UpstreamResponseError("Upstream completion message.content must be a string or null.")

    if upstream_reasoning_parts:
        message["reasoning_content"] = "\n".join(upstream_reasoning_parts)
    else:
        message.pop("reasoning_content", None)

    tool_calls = message.get("tool_calls")
    if tool_calls:
        message["content"] = visible if visible else None
    else:
        message["content"] = visible

    return cleaned, visible, tool_calls


def _merge_usage(first: Any, second: Any) -> dict[str, int] | None:
    if not isinstance(first, dict) and not isinstance(second, dict):
        return None
    u1 = first if isinstance(first, dict) else {}
    u2 = second if isinstance(second, dict) else {}
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v1 = u1.get(key)
        v2 = u2.get(key)
        if isinstance(v1, int) or isinstance(v2, int):
            out[key] = (v1 if isinstance(v1, int) else 0) + (v2 if isinstance(v2, int) else 0)
    return out or None


def extract_stream_error(chunk: dict[str, Any]) -> tuple[str, str] | None:
    """Detect an in-band upstream error object emitted on an SSE ``data:`` line."""
    err = chunk.get("error")
    if err is None:
        return None
    if isinstance(err, dict):
        msg = str(err.get("message") or "Upstream stream returned an error.")
        code = str(err.get("code") or "upstream_stream_error")
        return code, msg
    if isinstance(err, str) and err.strip():
        return "upstream_stream_error", err.strip()
    return "upstream_stream_error", "Upstream stream returned an error."


def start_stream_pump(
    stream_iter: AsyncIterator[dict[str, Any]],
) -> tuple[asyncio.Queue[tuple[Any, BaseException | None]], asyncio.Task[None]]:
    """Pump an async iterator in one dedicated task that also owns ``aclose()``.

    Isolating iteration and ``aclose()`` inside a single task prevents Python 3.11
    ``RuntimeError: aclose(): asynchronous generator is already running`` on client disconnect.
    """
    queue: asyncio.Queue[tuple[Any, BaseException | None]] = asyncio.Queue(maxsize=1)

    async def _pump() -> None:
        try:
            async for chunk in stream_iter:
                await queue.put((chunk, None))
            await queue.put((STREAM_END, None))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            # Await queue space instead of put_nowait so an exception raised while
            # the 1-slot queue still holds an unread chunk is never dropped.
            await queue.put((None, exc))
        finally:
            aclose = getattr(stream_iter, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass

    task = asyncio.create_task(_pump(), name="chat-stream-pump")
    return queue, task


async def next_pumped_chunk(
    queue: asyncio.Queue[tuple[Any, BaseException | None]],
    timeout_s: float,
    *,
    pump_task: asyncio.Task[None] | None = None,
    disconnect_task: asyncio.Task[bool] | None = None,
) -> tuple[Any, BaseException | None]:
    """Pull the next pumped item within ``timeout_s``, also watching pump exit and client disconnect."""
    if disconnect_task is not None and disconnect_task.done():
        if not disconnect_task.cancelled() and disconnect_task.exception() is None and bool(disconnect_task.result()):
            return STREAM_DISCONNECTED, None
        disconnect_task = None

    if timeout_s <= 0:
        raise asyncio.TimeoutError()

    if not queue.empty():
        return queue.get_nowait()

    if pump_task is not None and pump_task.done():
        if not queue.empty():
            return queue.get_nowait()
        if not pump_task.cancelled():
            p_exc = pump_task.exception()
            if p_exc is not None:
                return None, p_exc
        return None, RuntimeError("Upstream stream pump ended unexpectedly.")

    get_task: asyncio.Task[tuple[Any, BaseException | None]] = asyncio.create_task(queue.get())
    deadline_at = time.monotonic() + timeout_s
    watch: set[asyncio.Task[Any]] = {get_task}
    if pump_task is not None:
        watch.add(pump_task)
    if disconnect_task is not None:
        watch.add(disconnect_task)

    try:
        while True:
            rem = deadline_at - time.monotonic()
            if rem <= 0:
                await cancel_tasks_bounded([get_task], timeout_s=0.1)
                raise asyncio.TimeoutError()
            done, _ = await asyncio.wait(watch, timeout=rem, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                await cancel_tasks_bounded([get_task], timeout_s=0.1)
                raise asyncio.TimeoutError()

            if disconnect_task is not None and disconnect_task in done:
                watch.discard(disconnect_task)
                disconnected = (
                    not disconnect_task.cancelled()
                    and disconnect_task.exception() is None
                    and bool(disconnect_task.result())
                )
                disconnect_task = None
                if disconnected:
                    await cancel_tasks_bounded([get_task], timeout_s=0.1)
                    return STREAM_DISCONNECTED, None

            if get_task in done:
                return get_task.result()

            if pump_task is not None and pump_task in done:
                await cancel_tasks_bounded([get_task], timeout_s=0.1)
                if not queue.empty():
                    return queue.get_nowait()
                if not pump_task.cancelled():
                    p_exc = pump_task.exception()
                    if p_exc is not None:
                        return None, p_exc
                return None, RuntimeError("Upstream stream pump ended unexpectedly.")
    except asyncio.CancelledError:
        get_task.cancel()
        raise


async def _anext_chunk(stream_iter: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    return await anext(stream_iter)


async def _safe_aclose(stream_iter: Any) -> None:
    aclose = getattr(stream_iter, "aclose", None)
    if callable(aclose):
        try:
            await aclose()
        except Exception:
            pass


async def resolve_chat_model(
    engine: ChatEngine,
    settings: Settings,
    requested_model: str,
    *,
    timeout_s: float,
    require_exact_alias_target: bool = False,
) -> tuple[str, bool]:
    """Resolve a client model name through configured aliases and the chat engine.

    Returns ``(resolved_model, aliased)``, where ``aliased`` is True whenever
    ``requested_model`` matched ``settings.llm_model_aliases`` or resolved to
    a different local model id.
    """
    if requested_model and requested_model in settings.llm_model_aliases:
        target = settings.llm_model_aliases[requested_model]
        if target and target != "*":
            resolved = await engine.resolve_alias_target(target, timeout_s=timeout_s)
            if require_exact_alias_target and resolved != target:
                raise NotFoundError("The configured deployment target is unavailable.", code="DeploymentNotFound")
        else:
            resolved = await engine.resolve_model("", timeout_s=timeout_s)
        return resolved, True
    resolved = await engine.resolve_model(requested_model, timeout_s=timeout_s)
    aliased = bool(requested_model) and resolved != requested_model
    return resolved, aliased


async def execute_chat_completion(
    *,
    engine: ChatEngine,
    body: dict[str, Any],
    settings: Settings,
    deadline_s: float,
    request: Request | None,
    resolution_out: dict[str, Any] | None = None,
    require_exact_alias_target: bool = False,
) -> tuple[dict[str, Any], list[str], int]:
    """Run a non-streaming chat completion with adaptation, reasoning cleanup, and validation retries."""
    validated = _validate_request_body(body)
    deadline_at = time.monotonic() + deadline_s

    def _remaining() -> float:
        rem = deadline_at - time.monotonic()
        if rem <= 0:
            raise DeadlineExceededError("chat", deadline_s)
        return rem

    requested_model = validate_model_name(validated.get("model"))
    if resolution_out is not None:
        resolution_out["requested_model"] = requested_model
        resolution_out["aliased"] = bool(requested_model and requested_model in settings.llm_model_aliases)
    resolved_model, aliased = await run_with_deadline(
        resolve_chat_model(engine, settings, requested_model, timeout_s=_remaining(),
                           require_exact_alias_target=require_exact_alias_target),
        deadline_s=_remaining(),
        job="chat",
        request=request,
    )
    if resolution_out is not None:
        resolution_out["resolved_model"] = resolved_model
        resolution_out["aliased"] = aliased
    adapted, adaptations = adapt_chat_payload(validated, settings, resolved_model)
    adapted["stream"] = False

    declared_tools = _declared_tool_names(validated)
    tool_choice = validated.get("tool_choice")
    require_tool, forced_tool_name = _required_tool_name(tool_choice)
    rf = validated.get("response_format")
    schema: dict[str, Any] | None = (
        rf["json_schema"]["schema"] if isinstance(rf, dict) and rf.get("type") == "json_schema" else None
    )
    compiled_validator = compile_offline_schema_validator(schema) if schema is not None else None

    first_usage: Any = None
    cumulative_usage: dict[str, int] | None = None
    retries = 0
    current_payload = adapted

    for attempt in range(2):
        rem = _remaining()
        raw_resp = await run_with_deadline(
            engine.complete(current_payload, timeout_s=rem),
            deadline_s=rem,
            job="chat",
            request=request,
        )
        cleaned, visible, tool_calls = _clean_completion_response(raw_resp)
        if attempt == 0:
            first_usage = cleaned.get("usage")
            cumulative_usage = _merge_usage(None, first_usage)
        else:
            cumulative_usage = _merge_usage(cumulative_usage, cleaned.get("usage"))
            if cumulative_usage is not None:
                cleaned["usage"] = cumulative_usage

        # 1. Validate tool calls when present.
        if tool_calls is not None and (not isinstance(tool_calls, list) or len(tool_calls) > 0):
            normalized_tcs, tc_errors = _validate_tool_calls(tool_calls, declared_tools, tool_choice)
            if tc_errors:
                summary = "; ".join(msg for _, msg in tc_errors)
                if attempt == 0:
                    retries += 1
                    err_by_id = dict(tc_errors)
                    retry_msgs = copy.deepcopy(current_payload["messages"])
                    if tool_choice == "none":
                        retry_msgs.append(
                            {
                                "role": "user",
                                "content": "Error: tool_choice is 'none'. Reply with text only and do not call tools.",
                            }
                        )
                    else:
                        retry_msgs.append(
                            {
                                "role": "assistant",
                                "content": visible or None,
                                "tool_calls": normalized_tcs,
                            }
                        )
                        for tc in normalized_tcs:
                            tc_id = tc["id"]
                            retry_msgs.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc_id,
                                    "content": (
                                        f"Error: {err_by_id[tc_id]} Please call only declared tools with valid JSON object arguments."
                                        if tc_id in err_by_id
                                        else "Not executed because another tool call in this turn was invalid."
                                    ),
                                }
                            )
                    current_payload = {**current_payload, "messages": retry_msgs}
                    continue
                raise UpstreamResponseError(
                    f"Model produced invalid tool call after 1 retry: {summary}",
                    status_code=502,
                    code="invalid_tool_call",
                )
            cleaned["choices"][0]["message"]["tool_calls"] = normalized_tcs
            return cleaned, adaptations, retries

        # 2. Enforce required tool_choice if no tool_calls were emitted.
        if require_tool:
            need = f"tool '{forced_tool_name}'" if forced_tool_name else "a declared tool"
            if attempt == 0:
                retries += 1
                retry_msgs = copy.deepcopy(current_payload["messages"])
                if visible:
                    retry_msgs.append({"role": "assistant", "content": visible})
                retry_msgs.append(
                    {
                        "role": "user",
                        "content": f"Error: tool_choice requires calling {need}. Please respond with a valid tool call.",
                    }
                )
                current_payload = {**current_payload, "messages": retry_msgs}
                continue
            raise UpstreamResponseError(
                f"Model did not call required {need} after 1 retry.",
                status_code=502,
                code="invalid_tool_call",
            )

        # 3. Reject empty visible content (including reasoning-only outputs).
        if not visible.strip():
            raise UpstreamResponseError(
                "Model returned an empty completion (no visible content; reasoning-only output is rejected).",
                status_code=502,
                code="empty_completion",
            )

        # 4. Validate JSON-schema output and retry once on failure.
        if schema is not None:
            schema_err = _validate_json_schema_content(visible, schema, validator=compiled_validator)
            if schema_err is not None:
                if attempt == 0:
                    retries += 1
                    retry_msgs = copy.deepcopy(current_payload["messages"])
                    retry_msgs.append({"role": "assistant", "content": visible})
                    retry_msgs.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed JSON schema validation: {schema_err}. "
                                "Reply with valid JSON matching the requested schema only."
                            ),
                        }
                    )
                    current_payload = {**current_payload, "messages": retry_msgs}
                    continue
                raise UpstreamResponseError(
                    f"Model output failed JSON schema validation after 1 retry: {schema_err}",
                    status_code=502,
                    code="schema_validation_failed",
                )

        return cleaned, adaptations, retries

    raise UpstreamResponseError("Chat completion failed unexpectedly.", status_code=502)


def _process_stream_chunk(chunk: dict[str, Any], filt: ReasoningStreamFilter) -> tuple[dict[str, Any], bool]:
    """Filter reasoning out of a streamed chat chunk. Returns ``(cleaned_chunk, has_visible_or_tool)``."""
    out = copy.deepcopy(chunk)
    choices = out.get("choices")
    has_output = False
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return out, False

    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return out, False

    reas_parts: list[str] = []
    rc = delta.get("reasoning_content")
    r_alt = delta.get("reasoning")
    rc_str = rc if isinstance(rc, str) and rc else ""
    r_alt_str = r_alt if isinstance(r_alt, str) and r_alt else ""
    if rc_str:
        reas_parts.append(rc_str)
    if r_alt_str and r_alt_str != rc_str:
        reas_parts.append(r_alt_str)
    delta.pop("reasoning", None)

    content = delta.get("content")
    if isinstance(content, str) and content:
        vis, tag_reas = filt.feed(content)
        if tag_reas:
            reas_parts.append(tag_reas)
        if vis:
            delta["content"] = vis
            if vis.strip():
                has_output = True
        else:
            delta.pop("content", None)

    if reas_parts:
        delta["reasoning_content"] = "".join(reas_parts)

    if delta.get("tool_calls"):
        has_output = True

    return out, has_output


@router.get("/v1/models")
async def list_models(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: ChatEngine = registry.require_ready("chat")
    deadline_s = effective_deadline(settings.chat_deadline_s, request)
    try:
        models = await run_with_deadline(
            engine.list_models(timeout_s=deadline_s),
            deadline_s=deadline_s,
            job="chat",
            request=request,
        )
    except GatewayError as exc:
        call_logger.record(
            job="chat",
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
            job="chat",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(f"Chat engine failed ({type(exc).__name__}).", code="engine_error") from exc

    data = [
        {"id": m.id, "object": "model", "created": m.created, "owned_by": m.owned_by}
        for m in models
    ]
    seen_ids = {m.id for m in models}
    for alias_id in settings.llm_model_aliases:
        if alias_id not in seen_ids:
            data.append({"id": alias_id, "object": "model", "created": 0, "owned_by": "alias"})
            seen_ids.add(alias_id)

    resp = JSONResponse({"object": "list", "data": data})
    call_logger.record(
        job="chat",
        engine=engine.engine_label,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"models": len(data)},
    )
    mark_call_logged(request)
    return resp


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    return await _chat_completions(request)


@azure_router.post("/openai/deployments/{deployment}/chat/completions")
async def azure_chat_completions(request: Request, deployment: str) -> Any:
    settings: Settings = request.app.state.settings
    if not _AZURE_DEPLOYMENT_RE.fullmatch(deployment):
        raise InvalidRequestError("Invalid deployment name.", code="invalid_deployment")
    if deployment not in settings.llm_model_aliases:
        raise NotFoundError("The deployment is not configured.", code="DeploymentNotFound")
    versions = request.query_params.getlist("api-version")
    if len(versions) != 1 or versions[0] not in _AZURE_CHAT_API_VERSIONS:
        raise InvalidRequestError("Supply one supported api-version for Azure chat completions.", code="invalid_api_version")
    return await _chat_completions(request, deployment=deployment)


async def _chat_completions(request: Request, *, deployment: str | None = None) -> Any:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: ChatEngine = registry.require_ready("chat")
    deadline_s = effective_deadline(settings.chat_deadline_s, request)

    raw_body = await read_json_body(request)
    if deployment is not None and isinstance(raw_body, dict):
        if "model" in raw_body and raw_body["model"] != deployment:
            raise InvalidRequestError("Field 'model' must match the deployment in the URL.", code="deployment_model_mismatch")
        raw_body["model"] = deployment
    validated = _validate_request_body(raw_body)
    is_stream = bool(validated.get("stream", False))
    input_chars = sum(len(str(m.get("content", ""))) for m in validated["messages"])
    tool_count = len(validated.get("tools") or [])
    requested_model = validate_model_name(validated.get("model"))

    if not is_stream:
        resolution: dict[str, Any] = {
            "requested_model": requested_model,
            "resolved_model": "",
            "aliased": bool(requested_model and requested_model in settings.llm_model_aliases),
        }
        try:
            result, adaptations, retries = await execute_chat_completion(
                engine=engine,
                body=validated,
                settings=settings,
                deadline_s=deadline_s,
                request=request,
                resolution_out=resolution,
                require_exact_alias_target=deployment is not None,
            )
        except GatewayError as exc:
            outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
            call_logger.record(
                job="chat",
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
                job="chat",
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

        headers: dict[str, str] = {}
        if adaptations:
            headers["X-Gateway-Adapted-Params"] = ",".join(adaptations)
        resp = JSONResponse(result, status_code=200, headers=headers)

        usage = result.get("usage") or {}
        call_logger.record(
            job="chat",
            engine=engine.engine_label,
            model=str(result.get("model") or resolution.get("resolved_model") or ""),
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
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            },
        )
        mark_call_logged(request)
        return resp

    # Streaming path: resolve model and pull first chunk before committing HTTP 200.
    deadline_at = time.monotonic() + deadline_s

    def _remaining() -> float:
        rem = deadline_at - time.monotonic()
        if rem <= 0:
            raise DeadlineExceededError("chat", deadline_s)
        return rem

    resolved_model = ""
    aliased = bool(requested_model and requested_model in settings.llm_model_aliases)
    try:
        resolved_model, aliased = await run_with_deadline(
            resolve_chat_model(engine, settings, requested_model, timeout_s=_remaining(),
                               require_exact_alias_target=deployment is not None),
            deadline_s=_remaining(),
            job="chat",
            request=request,
        )
        adapted, adaptations = adapt_chat_payload(validated, settings, resolved_model)
        adapted["stream"] = True

        stream_iter = engine.stream(adapted, timeout_s=_remaining())
        try:
            first_chunk = await run_with_deadline(
                _anext_chunk(stream_iter),
                deadline_s=_remaining(),
                job="chat",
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
            job="chat",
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
            job="chat",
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

    headers = {}
    if adaptations:
        headers["X-Gateway-Adapted-Params"] = ",".join(adaptations)

    async def _sse_generator() -> Any:
        filt = ReasoningStreamFilter()
        saw_visible_or_tool = False
        chunks_sent = 0
        outcome = "ok"
        status_code = 200
        error_code: str | None = None
        stream_finished = False
        chunk_queue, pump_task = start_stream_pump(stream_iter)
        disconnect_task: asyncio.Task[bool] | None = asyncio.create_task(_watch_disconnect(request))

        try:
            cleaned, has_out = _process_stream_chunk(first_chunk, filt)
            if has_out:
                saw_visible_or_tool = True
            chunks_sent += 1
            yield f"data: {json.dumps(cleaned, ensure_ascii=True)}\n\n"

            while True:
                rem = deadline_at - time.monotonic()
                if rem <= 0:
                    outcome = "timeout"
                    status_code = 504
                    error_code = "deadline_exceeded"
                    err_evt = {
                        "error": {
                            "message": f"Stream exceeded deadline of {deadline_s:.1f}s.",
                            "type": "timeout_error",
                            "code": "deadline_exceeded",
                        }
                    }
                    yield f"data: {json.dumps(err_evt)}\n\n"
                    yield "data: [DONE]\n\n"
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
                    err_evt = {
                        "error": {
                            "message": f"Stream exceeded deadline of {deadline_s:.1f}s.",
                            "type": "timeout_error",
                            "code": "deadline_exceeded",
                        }
                    }
                    yield f"data: {json.dumps(err_evt)}\n\n"
                    yield "data: [DONE]\n\n"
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
                    err_evt = {
                        "error": {
                            "message": err_msg,
                            "type": "upstream_error",
                            "code": "upstream_stream_error",
                        }
                    }
                    yield f"data: {json.dumps(err_evt)}\n\n"
                    yield "data: [DONE]\n\n"
                    stream_finished = True
                    return

                cleaned, has_out = _process_stream_chunk(raw_chunk, filt)
                if has_out:
                    saw_visible_or_tool = True
                chunks_sent += 1
                yield f"data: {json.dumps(cleaned, ensure_ascii=True)}\n\n"

            rem_vis, rem_reas = filt.flush()
            if rem_vis or rem_reas:
                delta: dict[str, Any] = {}
                if rem_vis:
                    delta["content"] = rem_vis
                    if rem_vis.strip():
                        saw_visible_or_tool = True
                if rem_reas:
                    delta["reasoning_content"] = rem_reas
                flush_chunk = {
                    "id": str(first_chunk.get("id") or "chatcmpl-stream"),
                    "object": "chat.completion.chunk",
                    "created": int(first_chunk.get("created") or time.time()),
                    "model": resolved_model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                chunks_sent += 1
                yield f"data: {json.dumps(flush_chunk, ensure_ascii=True)}\n\n"

            if not saw_visible_or_tool:
                outcome = "error"
                status_code = 502
                error_code = "empty_completion"
                err_evt = {
                    "error": {
                        "message": "Model returned an empty stream (reasoning only or no visible text).",
                        "type": "upstream_error",
                        "code": "empty_completion",
                    }
                }
                yield f"data: {json.dumps(err_evt)}\n\n"

            yield "data: [DONE]\n\n"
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
            err_evt = {"error": {"message": exc.message, "type": exc.error_type, "code": exc.code}}
            yield f"data: {json.dumps(err_evt)}\n\n"
            yield "data: [DONE]\n\n"
            stream_finished = True
        except Exception as exc:
            outcome = "error"
            status_code = 502
            error_code = "engine_error"
            err_evt = {
                "error": {
                    "message": f"Upstream stream failed ({type(exc).__name__}).",
                    "type": "upstream_error",
                    "code": "engine_error",
                }
            }
            yield f"data: {json.dumps(err_evt)}\n\n"
            yield "data: [DONE]\n\n"
            stream_finished = True
        finally:
            bg_tasks: list[asyncio.Task[Any]] = [pump_task]
            if disconnect_task is not None:
                bg_tasks.append(disconnect_task)
            for t in bg_tasks:
                if not t.done():
                    t.cancel()
            call_logger.record(
                job="chat",
                engine=engine.engine_label,
                model=resolved_model,
                requested_model=requested_model or None,
                aliased=aliased,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome=outcome,
                status_code=status_code,
                sizes={"input_chars": input_chars, "tools": tool_count, "chunks": chunks_sent, "stream": True},
                error_code=error_code,
            )
            try:
                await cancel_tasks_bounded(bg_tasks, timeout_s=0.5)
            except (asyncio.CancelledError, GeneratorExit):
                pass

    try:
        resp = StreamingResponse(_sse_generator(), media_type="text/event-stream", headers=headers)
    except Exception:
        await _safe_aclose(stream_iter)
        raise
    mark_call_logged(request)
    return resp
