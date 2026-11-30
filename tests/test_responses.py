"""Tests for POST /v1/responses (documented subset translated to chat completions)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from gateway.engines.chat_upstream import OpenAICompatibleChatEngine
from tests.conftest import build_app
from tests.fake_upstream import ScriptedUpstream


def _responses_app(tmp_path: Path, upstream: ScriptedUpstream, **overrides: Any):
    engine = OpenAICompatibleChatEngine(base_url=upstream.base_url, transport=upstream.transport())
    return build_app(tmp_path, engines={"chat": engine}, **overrides)


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = ""
    for line in text.splitlines():
        if line.startswith("event: "):
            current_event = line[7:].strip()
        elif line.startswith("data: "):
            events.append((current_event, json.loads(line[6:])))
    return events


def test_responses_text_input_instructions_and_usage(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-test-llm"])
    upstream.push_json(
        content="<think>internal</think>Summary text.",
        usage={"prompt_tokens": 14, "completion_tokens": 7, "total_tokens": 21},
    )
    app = _responses_app(tmp_path, upstream)

    with TestClient(app) as client:
        r = client.post(
            "/v1/responses",
            json={
                "model": "local-test-llm",
                "instructions": "Be concise.",
                "input": "Summarise the session.",
                "max_output_tokens": 64,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "response"
        assert body["status"] == "completed"
        assert body["output_text"] == "Summary text."
        assert body["output"][0]["type"] == "message"
        assert body["output"][0]["content"][0]["text"] == "Summary text."
        assert body["usage"] == {"input_tokens": 14, "output_tokens": 7, "total_tokens": 21}

        sent = upstream.requests[0]
        assert sent["messages"] == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Summarise the session."},
        ]
        assert sent["max_tokens"] == 64
        assert "max_output_tokens->max_tokens" in r.headers["x-gateway-adapted-params"]


def test_responses_message_list_function_tools_and_json_schema(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-test-llm"])
    # 1st request: function tool call returned as function_call output item.
    upstream.push_json(
        content=None,
        tool_calls=[
            {"id": "call_99", "type": "function", "function": {"name": "lookup_topic", "arguments": '{"topic":"transit"}'}}
        ],
    )
    # 2nd request: json_schema text format fails once, succeeds on retry.
    upstream.push_json(content='{"count": "not-an-int"}')
    upstream.push_json(content='{"count": 3}')
    app = _responses_app(tmp_path, upstream)

    with TestClient(app) as client:
        r_tool = client.post(
            "/v1/responses",
            json={
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "Look up transit."}]},
                ],
                "tools": [
                    {
                        "type": "function",
                        "name": "lookup_topic",
                        "description": "Search topic",
                        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}},
                    }
                ],
                "tool_choice": {"type": "function", "name": "lookup_topic"},
            },
        )
        assert r_tool.status_code == 200
        out = r_tool.json()["output"]
        assert len(out) == 1
        assert out[0]["type"] == "function_call"
        assert out[0]["call_id"] == "call_99"
        assert out[0]["name"] == "lookup_topic"
        assert json.loads(out[0]["arguments"]) == {"topic": "transit"}

        r_schema = client.post(
            "/v1/responses",
            json={
                "input": "Count items.",
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "counter",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"count": {"type": "integer"}},
                            "required": ["count"],
                        },
                    }
                },
            },
        )
        assert r_schema.status_code == 200
        assert json.loads(r_schema.json()["output_text"]) == {"count": 3}
        # 1 call for r_tool + 2 calls (initial + 1 retry) for r_schema = 3 calls total.
        assert len(upstream.requests) == 3


def test_responses_streaming_events_and_reasoning_filter(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-test-llm"])
    upstream.push_stream(
        [
            {"id": "c1", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "<think>plan</think>Hello "}, "finish_reason": None}]},
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "model": "local-test-llm",
                "choices": [{"index": 0, "delta": {"content": "citizen"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            },
        ]
    )
    app = _responses_app(tmp_path, upstream)

    with TestClient(app) as client:
        r = client.post("/v1/responses", json={"input": "Greet", "stream": True})
        assert r.status_code == 200
        events = _parse_sse(r.text)

        names = [name for name, _ in events]
        assert names == [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
        assert [p["sequence_number"] for _, p in events] == list(range(len(events)))
        deltas = [p["delta"] for n, p in events if n == "response.output_text.delta"]
        assert "".join(deltas) == "Hello citizen"
        completed_resp = events[-1][1]["response"]
        assert completed_resp["output_text"] == "Hello citizen"
        assert completed_resp["usage"] == {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}


def test_responses_streaming_tool_calls_incomplete_and_in_band_error(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-test-llm"])
    # 1. Streamed function call deltas must NOT fail with empty_completion.
    upstream.push_stream(
        [
            {
                "id": "tc1",
                "object": "chat.completion.chunk",
                "model": "local-test-llm",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_s1", "type": "function", "function": {"name": "lookup_topic", "arguments": '{"topic":'}}
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "tc1",
                "object": "chat.completion.chunk",
                "model": "local-test-llm",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"bikes"}'}}
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ]
    )
    # 2. Non-streaming length truncation -> status incomplete with incomplete_details.
    upstream.push_json(content="Truncated answer", finish_reason="length")
    # 3. Streaming length truncation -> response.incomplete.
    upstream.push_stream(
        [
            {"id": "len1", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "Cut off"}, "finish_reason": "length"}]},
        ]
    )
    # 4. In-band upstream error mid-stream -> response.failed.
    upstream.push_stream(
        [
            {"id": "err1", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "Start"}, "finish_reason": None}]},
            {"error": {"message": "upstream crashed"}},
        ]
    )
    # 5. Streamed function call cut off by max_output_tokens -> item status must be 'incomplete'.
    upstream.push_stream(
        [
            {
                "id": "tc_len",
                "object": "chat.completion.chunk",
                "model": "local-test-llm",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_cut", "type": "function", "function": {"name": "lookup_topic", "arguments": '{"topic": "bi'}}
                            ]
                        },
                        "finish_reason": "length",
                    }
                ],
            }
        ]
    )
    app = _responses_app(tmp_path, upstream)

    with TestClient(app) as client:
        r_tc = client.post(
            "/v1/responses",
            json={
                "input": "Search bikes",
                "tools": [{"type": "function", "name": "lookup_topic"}],
                "stream": True,
            },
        )
        assert r_tc.status_code == 200
        tc_events = _parse_sse(r_tc.text)
        tc_names = [n for n, _ in tc_events]
        assert tc_names == [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
        assert [p["sequence_number"] for _, p in tc_events] == list(range(len(tc_events)))
        args_done = next(p for n, p in tc_events if n == "response.function_call_arguments.done")
        assert args_done["name"] == "lookup_topic"
        fc_out = tc_events[-1][1]["response"]["output"][0]
        assert fc_out["type"] == "function_call"
        assert fc_out["status"] == "completed"
        assert fc_out["call_id"] == "call_s1"
        assert fc_out["name"] == "lookup_topic"
        assert json.loads(fc_out["arguments"]) == {"topic": "bikes"}

        r_inc = client.post("/v1/responses", json={"input": "Long", "max_output_tokens": 4})
        assert r_inc.status_code == 200
        assert r_inc.json()["status"] == "incomplete"
        assert r_inc.json()["incomplete_details"] == {"reason": "max_output_tokens"}

        r_inc_stream = client.post("/v1/responses", json={"input": "Long", "max_output_tokens": 4, "stream": True})
        assert r_inc_stream.status_code == 200
        inc_events = _parse_sse(r_inc_stream.text)
        assert inc_events[-1][0] == "response.incomplete"
        assert inc_events[-1][1]["response"]["status"] == "incomplete"
        assert inc_events[-1][1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}

        r_err_stream = client.post("/v1/responses", json={"input": "Fail", "stream": True})
        assert r_err_stream.status_code == 200
        err_events = _parse_sse(r_err_stream.text)
        assert err_events[-1][0] == "response.failed"
        assert err_events[-1][1]["response"]["error"]["code"] == "upstream_stream_error"

        r_tc_inc = client.post(
            "/v1/responses",
            json={
                "input": "Search bikes",
                "tools": [{"type": "function", "name": "lookup_topic"}],
                "max_output_tokens": 8,
                "stream": True,
            },
        )
        assert r_tc_inc.status_code == 200
        tc_inc_events = _parse_sse(r_tc_inc.text)
        assert tc_inc_events[-1][0] == "response.incomplete"
        tc_inc_done_args = next(p for n, p in tc_inc_events if n == "response.function_call_arguments.done")
        assert tc_inc_done_args["name"] == "lookup_topic"
        tc_inc_item_done = next(p for n, p in tc_inc_events if n == "response.output_item.done")
        assert tc_inc_item_done["item"]["status"] == "incomplete"
        assert tc_inc_events[-1][1]["response"]["output"][0]["status"] == "incomplete"


def test_responses_rejects_unsupported_fields_with_400(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-test-llm"])
    app = _responses_app(tmp_path, upstream)

    with TestClient(app) as client:
        for bad_payload in (
            {"input": "hi", "previous_response_id": "resp_123"},
            {"input": "hi", "background": True},
            {"input": "hi", "store": True},
            {"input": "hi", "reasoning": {"effort": "high"}},
            {"input": "hi", "reasoning_effort": "low"},
            {"input": "hi", "tools": [{"type": "web_search"}]},
            {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:..."}]}]},
            {"input": "hi", "text": {"format": {"type": "json_object"}}},
        ):
            r = client.post("/v1/responses", json=bad_payload)
            assert r.status_code == 400, f"Expected 400 for {bad_payload}, got {r.status_code}"
        # None of those invalid requests may reach the upstream server.
        assert len(upstream.requests) == 0


def test_responses_503_before_warmup(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-test-llm"])
    app = _responses_app(tmp_path, upstream, warm_on_startup=False, retry_after_s=4)

    with TestClient(app) as client:
        r = client.post("/v1/responses", json={"input": "hi"})
        assert r.status_code == 503
        assert r.headers["retry-after"] == "4"


def test_responses_streaming_client_disconnect_noticed_under_asgi_spec_2_4(tmp_path: Path) -> None:
    """Under ASGI spec_version 2.4 (uvicorn 0.31.1), client disconnect on /v1/responses cancels upstream and logs 499."""
    cancelled_in_iter = 0

    class _CancellableStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal cancelled_in_iter
            first = {
                "id": "r-24",
                "object": "chat.completion.chunk",
                "model": "local-test-llm",
                "choices": [{"index": 0, "delta": {"content": "Part1"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first)}\n\n".encode("utf-8")
            try:
                await asyncio.sleep(0.45)
                yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                cancelled_in_iter += 1
                raise

    class _Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"object": "list", "data": [{"id": "local-test-llm"}]})
            if request.headers.get("x-gateway-warmup") == "1":
                return httpx.Response(
                    200,
                    json={"id": "w", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]},
                )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_CancellableStream())

    engine = OpenAICompatibleChatEngine(base_url="http://upstream.local/v1", transport=_Transport())
    app = build_app(tmp_path, engines={"chat": engine}, chat_deadline_s=5.0)

    async def _run() -> None:
        await app.state.registry.warm_all(timeout_s=2.0)
        body_bytes = json.dumps({"input": "hi", "stream": True}).encode("utf-8")
        body_sent = False
        first_chunk_sent = asyncio.Event()
        disconnected = False

        async def _receive() -> dict[str, Any]:
            nonlocal body_sent, disconnected
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await first_chunk_sent.wait()
            disconnected = True
            return {"type": "http.disconnect"}

        async def _send(message: dict[str, Any]) -> None:
            if disconnected:
                return
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk_sent.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/responses",
            "raw_path": b"/v1/responses",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "state": {},
        }
        try:
            await app(scope, _receive, _send)
        finally:
            await engine.close()

    asyncio.run(_run())
    assert cancelled_in_iter == 1
    last_log = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert last_log["outcome"] == "cancelled"
    assert last_log["status_code"] == 499
    assert last_log["error_code"] == "client_disconnected"
