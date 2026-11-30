"""Tests for POST /v1/chat/completions and GET /v1/models against an in-process fake upstream server."""
from __future__ import annotations

import asyncio
import json
import urllib.request
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
from starlette.requests import Request as StarletteRequest

from gateway.engines.chat_upstream import OpenAICompatibleChatEngine
from gateway.errors import ClientDisconnectedError
from gateway.routes.chat import ReasoningStreamFilter, next_pumped_chunk, start_stream_pump, strip_reasoning
from gateway.runtime import cancel_tasks_bounded, run_with_deadline
from tests.conftest import build_app
from tests.fake_upstream import ScriptedUpstream, SlowStreamTransport


def _chat_app(tmp_path: Path, upstream: ScriptedUpstream, **setting_overrides: Any):
    engine = OpenAICompatibleChatEngine(
        base_url=upstream.base_url,
        transport=upstream.transport(),
    )
    return build_app(tmp_path, engines={"chat": engine}, **setting_overrides)


def test_models_and_503_before_warmup(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["text-embedding-nomic", "gemma-4-26b"])
    app = _chat_app(tmp_path, upstream, warm_on_startup=False, retry_after_s=7)

    with TestClient(app) as client:
        r_models = client.get("/v1/models")
        assert r_models.status_code == 503
        assert r_models.headers["retry-after"] == "7"

        r_chat = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r_chat.status_code == 503
        assert r_chat.headers["retry-after"] == "7"

        warm_r = client.post("/admin/warm", json={"jobs": ["chat"]})
        assert warm_r.status_code == 200
        assert warm_r.json()["jobs"]["chat"]["warmed"] is True
        assert len(upstream.warmup_requests) == 1

        r_ok = client.get("/v1/models")
        assert r_ok.status_code == 200
        ids = [m["id"] for m in r_ok.json()["data"]]
        assert ids == ["text-embedding-nomic", "gemma-4-26b"]


def test_upstream_warm_requires_1_token_completion_and_disables_trust_env(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-test-llm"])
    upstream.fail_warmup_completion = True
    engine = OpenAICompatibleChatEngine(base_url=upstream.base_url, transport=upstream.transport())
    assert engine._get_client().trust_env is False

    app = build_app(tmp_path, engines={"chat": engine}, warm_on_startup=False)
    with TestClient(app) as client:
        # /models answers 200, but warm-up completion returns 503 -> slot stays unwarmed.
        r_fail = client.post("/admin/warm", json={"jobs": ["chat"]})
        assert r_fail.status_code == 503
        assert r_fail.json()["jobs"]["chat"]["warmed"] is False
        assert len(upstream.warmup_requests) == 1

        upstream.fail_warmup_completion = False
        r_ok = client.post("/admin/warm", json={"jobs": ["chat"]})
        assert r_ok.status_code == 200
        assert r_ok.json()["jobs"]["chat"]["warmed"] is True
        assert len(upstream.warmup_requests) == 2


def test_parameter_adaptation_and_call_log_privacy(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["text-embedding-nomic", "qwen3.6-local"])
    upstream.push_json(content="SecretCompletion999", model="qwen3.6-local")
    app = _chat_app(tmp_path, upstream)

    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-5",
                "messages": [
                    {"role": "developer", "content": "SecretSystemPrompt111"},
                    {"role": "user", "content": "SecretUserPrompt222"},
                ],
                "max_completion_tokens": 128,
                "reasoning_effort": "low",
                "store": True,
                "prompt_cache_key": "abc",
            },
        )
        assert r.status_code == 200
        body = r.json()
        # Response honestly reports the actual answering model, not the requested alias.
        assert body["model"] == "qwen3.6-local"
        assert body["choices"][0]["message"]["content"] == "SecretCompletion999"

        adapted_header = r.headers["x-gateway-adapted-params"]
        assert "model:gpt-5->qwen3.6-local" in adapted_header
        assert "max_completion_tokens->max_tokens" in adapted_header
        assert "role:developer->system" in adapted_header
        assert "dropped:store" in adapted_header
        assert "dropped:prompt_cache_key" in adapted_header

        sent = upstream.requests[0]
        assert sent["model"] == "qwen3.6-local"
        assert sent["max_tokens"] == 128
        assert "max_completion_tokens" not in sent
        assert sent["messages"][0]["role"] == "system"
        assert sent["reasoning_effort"] == "low"
        assert "store" not in sent
        assert "prompt_cache_key" not in sent

    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "SecretSystemPrompt111" not in log_text
    assert "SecretUserPrompt222" not in log_text
    assert "SecretCompletion999" not in log_text
    entry = json.loads(log_text.strip().splitlines()[-1])
    assert entry["job"] == "chat"
    assert entry["outcome"] == "ok"
    assert entry["status_code"] == 200


def test_reasoning_stripping_unit_cases_and_stream_stray_lt() -> None:
    assert strip_reasoning("<think>plan</think>\nFinal answer") == ("Final answer", "plan")
    assert strip_reasoning("<THINK>Upper case</THINK>Visible") == ("Visible", "Upper case")
    assert strip_reasoning("<Thought>Unclosed reasoning tail") == ("", "Unclosed reasoning tail")
    assert strip_reasoning("Pre-text</think>\nOnly after") == ("Only after", "Pre-text")
    assert strip_reasoning("Use <b>bold</b> text") == ("Use <b>bold</b> text", "")

    # Stray '<' inside the same feed buffer must not swallow a following reasoning tag.
    for sample in (
        "<think>a < b</think>Answer",
        "x < y <think>secret</think>Z",
        "<thinking>1 < 2 < 3</thinking>Done",
    ):
        expected_vis, expected_reas = strip_reasoning(sample)

        # Single-chunk feed.
        f_one = ReasoningStreamFilter()
        v1, r1 = f_one.feed(sample)
        v1f, r1f = f_one.flush()
        assert (v1 + v1f).strip() == expected_vis
        assert (r1 + r1f).strip() == expected_reas

        # Character-by-character feed.
        f_char = ReasoningStreamFilter()
        v_parts: list[str] = []
        r_parts: list[str] = []
        for ch in sample:
            vc, rc = f_char.feed(ch)
            v_parts.append(vc)
            r_parts.append(rc)
        vf, rf = f_char.flush()
        v_parts.append(vf)
        r_parts.append(rf)
        assert "".join(v_parts).strip() == expected_vis
        assert "".join(r_parts).strip() == expected_reas


def test_reasoning_kept_out_of_content_and_empty_rejected(tmp_path: Path) -> None:
    upstream = ScriptedUpstream()
    upstream.push_json(
        content="<THINK>hidden</THINK>\nClean answer",
        reasoning_content="extra thought",
        reasoning="extra thought",  # identical fallback field must not be doubled
    )
    upstream.push_json(content="", reasoning_content="model only thought")
    upstream.push_json(content="<think>unclosed thinking that hit token limit")
    app = _chat_app(tmp_path, upstream)

    with TestClient(app) as client:
        r1 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q1"}]})
        assert r1.status_code == 200
        msg1 = r1.json()["choices"][0]["message"]
        assert msg1["content"] == "Clean answer"
        assert msg1["reasoning_content"].count("extra thought") == 1
        assert "hidden" in msg1["reasoning_content"]

        # Reasoning-only via reasoning_content -> 502 empty_completion.
        r2 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q2"}]})
        assert r2.status_code == 502
        assert r2.json()["error"]["code"] == "empty_completion"

        # Unclosed <think> tag -> visible content is empty -> 502 empty_completion.
        r3 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q3"}]})
        assert r3.status_code == 502
        assert r3.json()["error"]["code"] == "empty_completion"


def test_streaming_strips_split_reasoning_tags_and_handles_in_band_errors(tmp_path: Path) -> None:
    upstream = ScriptedUpstream()
    upstream.push_stream(
        [
            {"id": "s1", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "<THI"}, "finish_reason": None}]},
            {"id": "s1", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "NK>secret</TH"}, "finish_reason": None}]},
            {"id": "s1", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "INK>Hello "}, "finish_reason": None}]},
            {"id": "s1", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}]},
        ]
    )
    # In-band upstream error on first chunk -> HTTP 502 before committing 200.
    upstream.push_stream([{"error": {"message": "context overflow", "code": "context_length"}}])
    # In-band upstream error mid-stream -> SSE error event and call log records error/502.
    upstream.push_stream(
        [
            {"id": "s2", "object": "chat.completion.chunk", "model": "local-test-llm", "choices": [{"index": 0, "delta": {"content": "Partial"}, "finish_reason": None}]},
            {"error": {"message": "upstream OOM"}},
        ]
    )
    app = _chat_app(tmp_path, upstream)

    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "stream"}], "stream": True},
        )
        assert r.status_code == 200
        visible = []
        reasoning = []
        for line in r.text.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            delta = obj["choices"][0]["delta"]
            if "content" in delta:
                visible.append(delta["content"])
            if "reasoning_content" in delta:
                reasoning.append(delta["reasoning_content"])

        assert "".join(visible) == "Hello world"
        assert "secret" not in "".join(visible)
        assert "".join(reasoning) == "secret"

        r_err1 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "err1"}], "stream": True},
        )
        assert r_err1.status_code == 502
        assert r_err1.json()["error"]["code"] == "upstream_stream_error"

        r_err2 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "err2"}], "stream": True},
        )
        assert r_err2.status_code == 200
        events = [
            json.loads(line[6:].strip())
            for line in r_err2.text.splitlines()
            if line.startswith("data: ") and line[6:].strip() != "[DONE]"
        ]
        assert any("error" in ev and ev["error"]["code"] == "upstream_stream_error" for ev in events)

    last_log = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert last_log["outcome"] == "error"
    assert last_log["status_code"] == 502
    assert last_log["error_code"] == "upstream_stream_error"


def test_json_schema_validation_retries_exactly_once_and_blocks_remote_refs(tmp_path: Path, monkeypatch) -> None:
    schema = {
        "type": "object",
        "properties": {"verdict": {"type": "string", "enum": ["pass", "fail"]}, "score": {"type": "integer"}},
        "required": ["verdict", "score"],
        "additionalProperties": False,
    }
    req_body = {
        "messages": [{"role": "user", "content": "Judge this"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "judge", "strict": True, "schema": schema},
        },
    }

    # Case 1: invalid first attempt, valid second attempt -> succeeds after exactly 1 retry.
    upstream1 = ScriptedUpstream()
    upstream1.push_json(content='{"verdict": "maybe", "score": "bad"}', usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    upstream1.push_json(content='{"verdict": "pass", "score": 9}', usage={"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26})
    app1 = _chat_app(tmp_path / "c1", upstream1)

    with TestClient(app1) as client:
        r = client.post("/v1/chat/completions", json=req_body)
        assert r.status_code == 200
        parsed = json.loads(r.json()["choices"][0]["message"]["content"])
        assert parsed == {"verdict": "pass", "score": 9}
        assert len(upstream1.requests) == 2
        assert r.json()["usage"] == {"prompt_tokens": 30, "completion_tokens": 11, "total_tokens": 41}
        assert "failed JSON schema validation" in upstream1.requests[1]["messages"][-1]["content"]

    # Case 2: invalid on both attempts -> returns 502 after exactly 2 upstream calls (1 retry).
    upstream2 = ScriptedUpstream()
    upstream2.push_json(content="not json at all")
    upstream2.push_json(content='{"verdict": "pass"}')  # missing required "score"
    upstream2.push_json(content='{"verdict": "pass", "score": 1}')  # must NOT be reached
    app2 = _chat_app(tmp_path / "c2", upstream2)

    with TestClient(app2) as client:
        r = client.post("/v1/chat/completions", json=req_body)
        assert r.status_code == 502
        assert r.json()["error"]["code"] == "schema_validation_failed"
        assert len(upstream2.requests) == 2

    # Case 3: remote $ref must be rejected with 400 up front without calling urlopen or the upstream model.
    def _forbid_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("urlopen must never be called during JSON schema validation")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)
    upstream3 = ScriptedUpstream()
    upstream3.push_json(content='{"a": "ok"}')
    app3 = _chat_app(tmp_path / "c3", upstream3)
    with TestClient(app3) as client:
        r_remote = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "evil",
                        "schema": {"$ref": "http://127.0.0.1:9/evil.json"},
                    },
                },
            },
        )
        assert r_remote.status_code == 400
        assert r_remote.json()["error"]["code"] == "invalid_json_schema"
        assert len(upstream3.requests) == 0

        # Local internal $ref inside the schema still works completely offline.
        r_local_ref = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "local_ref",
                        "schema": {
                            "$defs": {"val": {"type": "string"}},
                            "type": "object",
                            "properties": {"a": {"$ref": "#/$defs/val"}},
                            "required": ["a"],
                        },
                    },
                },
            },
        )
        assert r_local_ref.status_code == 200

        # Remote $dynamicRef, dangling local $ref, and non-string $schema must be rejected up front with 400.
        reqs_before = len(upstream3.requests)
        for bad_schema in (
            {"$dynamicRef": "http://127.0.0.1:9/evil.json"},
            {"type": "object", "properties": {"a": {"$ref": "#/$defs/does_not_exist"}}},
            {"$schema": 123, "type": "object"},
        ):
            r_bad_s = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "bad", "schema": bad_schema},
                    },
                },
            )
            assert r_bad_s.status_code == 400, f"Expected 400 for {bad_schema}, got {r_bad_s.status_code}"
            assert r_bad_s.json()["error"]["code"] == "invalid_json_schema"
        assert len(upstream3.requests) == reqs_before

        # A literal '$ref' string inside const/enum/default/examples is data, not a schema reference.
        upstream3.push_json(content='{"example_obj": {"$ref": "http://example.org/doc"}}')
        r_data_ref = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "data_const",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "example_obj": {"const": {"$ref": "http://example.org/doc"}},
                            },
                            "required": ["example_obj"],
                        },
                    },
                },
            },
        )
        assert r_data_ref.status_code == 200


def test_tool_call_validation_handles_undeclared_bad_json_and_tool_choice_none(tmp_path: Path) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_transcript",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            },
        }
    ]

    # Case 1: undeclared tool -> retried once with tool error -> valid tool call succeeds.
    upstream1 = ScriptedUpstream()
    upstream1.push_json(
        content=None,
        tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "drop_table", "arguments": "{}"}}],
    )
    upstream1.push_json(
        content=None,
        tool_calls=[
            {"id": "call_2", "type": "function", "function": {"name": "search_transcript", "arguments": '{"query":"budget"}'}}
        ],
    )
    app1 = _chat_app(tmp_path / "t1", upstream1)

    with TestClient(app1) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Find budget"}], "tools": tools},
        )
        assert r.status_code == 200
        assert len(upstream1.requests) == 2
        retry_msg = upstream1.requests[1]["messages"][-1]
        assert retry_msg["role"] == "tool"
        assert retry_msg["tool_call_id"] == "call_1"
        assert "Undeclared tool 'drop_table'" in retry_msg["content"]
        assert r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "search_transcript"

    # Case 2: invalid JSON arguments on both attempts -> 502 invalid_tool_call after exactly 2 calls.
    upstream2 = ScriptedUpstream()
    upstream2.push_json(
        content=None,
        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "search_transcript", "arguments": "{bad json"}}],
    )
    upstream2.push_json(
        content=None,
        tool_calls=[{"id": "c2", "type": "function", "function": {"name": "search_transcript", "arguments": "{still bad"}}],
    )
    app2 = _chat_app(tmp_path / "t2", upstream2)

    with TestClient(app2) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Find budget"}], "tools": tools},
        )
        assert r.status_code == 502
        assert r.json()["error"]["code"] == "invalid_tool_call"
        assert len(upstream2.requests) == 2

        # Undeclared tool_choice function rejected up front with 400.
        r_bad_tc = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": {"type": "function", "function": {"name": "nonexistent_fn"}},
            },
        )
        assert r_bad_tc.status_code == 400
        assert r_bad_tc.json()["error"]["code"] == "undeclared_tool_choice"


def test_resolve_model_refreshes_on_model_swap_and_rejects_bad_headers(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["old-model"])
    upstream.push_json(content="From new model", model="new-model")
    app = _chat_app(tmp_path, upstream)

    with TestClient(app) as client:
        # Operator swaps model on upstream after gateway startup.
        upstream.models = ["new-model"]
        r = client.post(
            "/v1/chat/completions",
            json={"model": "new-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
        assert upstream.requests[0]["model"] == "new-model"

        # Non-finite deadline headers must return 400.
        for bad_deadline in ("nan", "inf", "-inf", "0", "-1"):
            r_bad = client.post(
                "/v1/chat/completions",
                headers={"X-Request-Deadline-Seconds": bad_deadline},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_bad.status_code == 400, f"Expected 400 for deadline {bad_deadline!r}"

        # Non-ASCII model name must return 400 (never 500 during header encoding).
        r_bad_model = client.post(
            "/v1/chat/completions",
            json={"model": "gpt\u20135", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_bad_model.status_code == 400
        assert r_bad_model.json()["error"]["code"] == "invalid_model_name"


def test_deadline_exceeded_returns_504_and_cancels_upstream(tmp_path: Path) -> None:
    upstream = ScriptedUpstream()
    upstream.push_json(content="too late", block_until_cancelled=True)
    app = _chat_app(tmp_path, upstream, chat_deadline_s=0.15)

    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "slow"}]})
        assert r.status_code == 504
        assert r.json()["error"]["code"] == "deadline_exceeded"
        assert upstream.cancelled_requests == 1


def test_run_with_deadline_instant_coro_with_real_request_does_not_hang_or_leak_tasks() -> None:
    async def _run() -> None:
        release = asyncio.Event()

        async def _receive() -> dict[str, Any]:
            await release.wait()
            return {"type": "http.disconnect"}

        req = StarletteRequest(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [],
            },
            receive=_receive,
        )
        req._stream_consumed = True

        async def _instant() -> str:
            return "immediate-ok"

        before = len(asyncio.all_tasks())
        res = await run_with_deadline(_instant(), deadline_s=2.0, job="chat", request=req)
        assert res == "immediate-ok"
        # No watcher task may remain pending after run_with_deadline returns.
        assert len(asyncio.all_tasks()) == before

    asyncio.run(_run())


def test_client_disconnect_cancellation_observed_by_upstream(tmp_path: Path) -> None:
    # 1. Deterministic non-streaming disconnect propagation via real Starlette Request + receive().
    async def _run_disconnect() -> None:
        started = asyncio.Event()
        upstream = ScriptedUpstream()
        upstream.push_json(content="never delivered", started_event=started, block_until_cancelled=True)
        engine = OpenAICompatibleChatEngine(base_url=upstream.base_url, transport=upstream.transport())

        async def _receive() -> dict[str, Any]:
            await started.wait()
            return {"type": "http.disconnect"}

        req = StarletteRequest(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [],
            },
            receive=_receive,
        )
        req._stream_consumed = True

        await engine.warm(timeout_s=2.0)
        try:
            await run_with_deadline(
                engine.complete({"model": "local-test-llm", "messages": [{"role": "user", "content": "wait"}]}, timeout_s=5.0),
                deadline_s=5.0,
                job="chat",
                request=req,
            )
            raise AssertionError("Expected ClientDisconnectedError")
        except ClientDisconnectedError:
            pass
        finally:
            await engine.close()

        assert upstream.cancelled_requests == 1

    asyncio.run(_run_disconnect())

    # 2. Streaming pump cancellation propagation when consumer closes early (no aclose RuntimeError).
    slow_transport = SlowStreamTransport(delay_s=5.0)
    stream_engine = OpenAICompatibleChatEngine(base_url="http://upstream.local/v1", transport=slow_transport)

    async def _run_stream_cancel() -> None:
        it = stream_engine.stream(
            {"model": "local-test-llm", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            timeout_s=5.0,
        )
        first = await anext(it)
        assert first["choices"][0]["delta"]["content"] == "Part1"
        _queue, pump_task = start_stream_pump(it)
        await asyncio.sleep(0.02)
        await cancel_tasks_bounded([pump_task], timeout_s=0.5)
        assert pump_task.done()
        await stream_engine.close()

    asyncio.run(_run_stream_cancel())
    assert slow_transport.stream_closed_or_cancelled >= 1


def test_stream_pump_delivers_exception_when_queue_still_holds_chunk(tmp_path: Path) -> None:
    # 1. Direct pump unit test: an exception raised immediately after a yield (same loop tick,
    #    while the 1-slot queue still holds the unread chunk) must not be dropped.
    async def _run_unit() -> None:
        async def _chunk_then_raise():
            yield {"id": "c1", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}
            raise RuntimeError("immediate upstream failure")

        queue, pump_task = start_stream_pump(_chunk_then_raise())
        try:
            # Let the pump push chunk 1 and hit the exception before we consume chunk 1.
            await asyncio.sleep(0.02)
            item1, exc1 = await next_pumped_chunk(queue, timeout_s=0.25)
            assert exc1 is None
            assert item1["id"] == "c1"
            item2, exc2 = await next_pumped_chunk(queue, timeout_s=0.25)
            assert item2 is None
            assert isinstance(exc2, RuntimeError)
            assert "immediate upstream failure" in str(exc2)
        finally:
            await cancel_tasks_bounded([pump_task], timeout_s=0.25)

    asyncio.run(_run_unit())

    # 2. End-to-end SSE stream where one HTTP read contains a valid chunk followed immediately
    #    by a malformed JSON line: must report error promptly instead of waiting for deadline (504).
    class _ChunkThenBadLineStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            good = json.dumps(
                {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "model": "local-test-llm",
                    "choices": [{"index": 0, "delta": {"content": "First"}, "finish_reason": None}],
                }
            )
            good2 = json.dumps(
                {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "model": "local-test-llm",
                    "choices": [{"index": 0, "delta": {"content": "Second"}, "finish_reason": None}],
                }
            )
            yield f"data: {good}\n\n".encode("utf-8")
            # Second HTTP read delivers both chunk 2 and a malformed line without suspending between them.
            yield f"data: {good2}\n\ndata: {{bad json\n\n".encode("utf-8")

    class _BadLineTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"object": "list", "data": [{"id": "local-test-llm"}]})
            if request.headers.get("x-gateway-warmup") == "1":
                return httpx.Response(
                    200,
                    json={"id": "w", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]},
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ChunkThenBadLineStream(),
            )

    engine = OpenAICompatibleChatEngine(base_url="http://upstream.local/v1", transport=_BadLineTransport())
    app = build_app(tmp_path, engines={"chat": engine}, chat_deadline_s=0.4)
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r.status_code == 200
        events = [
            json.loads(line[6:].strip())
            for line in r.text.splitlines()
            if line.startswith("data: ") and line[6:].strip() != "[DONE]"
        ]
        err_events = [ev for ev in events if "error" in ev]
        assert err_events, f"Expected error event in SSE stream, got {events}"
        assert err_events[-1]["error"]["code"] != "deadline_exceeded"
    last_log = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert last_log["outcome"] == "error"
    assert last_log["status_code"] == 502


def test_streaming_client_disconnect_noticed_under_asgi_spec_2_4(tmp_path: Path) -> None:
    """Under ASGI spec_version 2.4 (uvicorn 0.31.1), client disconnect must still cancel generation and log 499."""
    cancelled_in_iter = 0

    class _CancellableSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal cancelled_in_iter
            first = {
                "id": "s-24",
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

    class _Spec24Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"object": "list", "data": [{"id": "local-test-llm"}]})
            if request.headers.get("x-gateway-warmup") == "1":
                return httpx.Response(
                    200,
                    json={"id": "w", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]},
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_CancellableSSEStream(),
            )

    engine = OpenAICompatibleChatEngine(base_url="http://upstream.local/v1", transport=_Spec24Transport())
    app = build_app(tmp_path, engines={"chat": engine}, chat_deadline_s=5.0)

    async def _run() -> None:
        await app.state.registry.warm_all(timeout_s=2.0)
        body_bytes = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode("utf-8")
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
                # Match uvicorn 0.31.1 send(), which silently returns when disconnected.
                return
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk_sent.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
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
