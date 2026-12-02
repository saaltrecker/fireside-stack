"""Tests for POST /v1/messages (minimal Anthropic Messages API subset)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from gateway.engines.chat_upstream import OpenAICompatibleChatEngine
from tests.conftest import build_app
from tests.fake_upstream import ScriptedUpstream


def _anthropic_app(tmp_path: Path, upstream: ScriptedUpstream, **setting_overrides: Any):
    engine = OpenAICompatibleChatEngine(
        base_url=upstream.base_url,
        transport=upstream.transport(),
    )
    return build_app(tmp_path, engines={"chat": engine}, **setting_overrides)


def test_collective_statement_shape_strips_reasoning_aliases_and_logs(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["qwen3-30b-local"])
    expected_json = json.dumps(
        {
            "id": "collective_statement",
            "title": "Collective Statement: Transit",
            "paragraphs": [
                {
                    "id": "shared_values",
                    "title": "Shared Values",
                    "sentences": [{"clauses": [{"text": "We support safer bike lanes.", "citations": [12]}]}],
                }
            ],
        }
    )
    upstream.push_json(
        content=f"<think>Drafting consensus...</think>\n{expected_json}",
        model="qwen3-30b-local",
        usage={"prompt_tokens": 210, "completion_tokens": 55, "total_tokens": 265},
    )
    app = _anthropic_app(
        tmp_path,
        upstream,
        llm_model_aliases={"claude-opus-4-8": "qwen3-30b-local"},
    )

    with TestClient(app) as client:
        r = client.post(
            "/v1/messages",
            headers={"x-api-key": "local-dummy", "anthropic-version": "2023-06-01"},
            json={
                "model": "claude-opus-4-8",
                "max_tokens": 8000,
                "output_config": {"effort": "medium"},
                "system": "SecretSystemFacilitator111",
                "messages": [{"role": "user", "content": "SecretCommentsData222"}],
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["type"] == "message"
        assert body["role"] == "assistant"
        assert body["id"].startswith("msg_")
        assert body["model"] == "qwen3-30b-local"
        assert body["stop_reason"] == "end_turn"
        assert body["stop_sequence"] is None
        assert body["usage"] == {"input_tokens": 210, "output_tokens": 55}
        assert len(body["content"]) == 1
        assert body["content"][0]["type"] == "text"
        parsed = json.loads(body["content"][0]["text"])
        assert parsed["id"] == "collective_statement"

        adapted = r.headers["x-gateway-adapted-params"]
        assert "output_config.effort->reasoning_effort" in adapted
        assert "model:claude-opus-4-8->qwen3-30b-local" in adapted

        sent = upstream.requests[0]
        assert sent["model"] == "qwen3-30b-local"
        assert sent["max_tokens"] == 8000
        assert sent["reasoning_effort"] == "medium"
        assert sent["messages"] == [
            {"role": "system", "content": "SecretSystemFacilitator111"},
            {"role": "user", "content": "SecretCommentsData222"},
        ]

    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "SecretSystemFacilitator111" not in log_text
    assert "SecretCommentsData222" not in log_text
    assert "safer bike lanes" not in log_text
    entry = json.loads(log_text.strip().splitlines()[-1])
    assert entry["job"] == "anthropic_messages"
    assert entry["model"] == "qwen3-30b-local"
    assert entry["requested_model"] == "claude-opus-4-8"
    assert entry["aliased"] is True
    assert entry["outcome"] == "ok"
    assert entry["sizes"]["input_tokens"] == 210
    assert entry["sizes"]["output_tokens"] == 55


def test_narrative_claude_block_content_and_dropped_effort(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-chat"])
    upstream.push_json(content='{"id":"ok"}', model="local-chat", finish_reason="length")
    app = _anthropic_app(
        tmp_path,
        upstream,
        llm_forward_reasoning_effort=False,
        llm_model_aliases={"claude-sonnet-5": "*"},
    )

    with TestClient(app) as client:
        r = client.post(
            "/v1/messages",
            json={
                "model": "claude-sonnet-5",
                "max_tokens": 4096,
                "output_config": {"effort": "medium"},
                "stop_sequences": ["</json>"],
                "metadata": {"user_id": "u1"},
                "system": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}],
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "<polis>"}, {"type": "text", "text": "data</polis>"}],
                    }
                ],
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["stop_reason"] == "max_tokens"
        assert body["content"] == [{"type": "text", "text": '{"id":"ok"}'}]

        adapted = r.headers["x-gateway-adapted-params"]
        assert "dropped:output_config.effort" in adapted
        assert "dropped:metadata" in adapted
        assert "stop_sequences->stop" in adapted
        assert "model:claude-sonnet-5->local-chat" in adapted

        sent = upstream.requests[0]
        assert "reasoning_effort" not in sent
        assert sent["stop"] == ["</json>"]
        assert sent["messages"] == [
            {"role": "system", "content": "Part A\nPart B"},
            {"role": "user", "content": "<polis>data</polis>"},
        ]


def test_topic_names_output_config_json_schema_retry(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-chat"])
    # First reply fails schema validation; second reply succeeds on single retry.
    upstream.push_json(content="not valid json", model="local-chat")
    upstream.push_json(
        content=json.dumps({"topics": [{"id": "0_0", "name": "Bike Lane Safety"}]}),
        model="local-chat",
    )
    app = _anthropic_app(
        tmp_path,
        upstream,
        llm_model_aliases={"claude-haiku-5-5": "local-chat"},
    )

    topic_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["topics"],
        "properties": {
            "topics": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "name"],
                    "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
                },
            }
        },
    }

    with TestClient(app) as client:
        r = client.post(
            "/v1/messages",
            headers={"x-api-key": "dummy", "anthropic-version": "2026-10-21"},
            json={
                "model": "claude-haiku-5-5",
                "max_tokens": 32000,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "Name these topics."}],
                "output_config": {
                    "format": {"type": "json_schema", "schema": topic_schema},
                },
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert json.loads(body["content"][0]["text"]) == {"topics": [{"id": "0_0", "name": "Bike Lane Safety"}]}
        assert len(upstream.requests) == 2
        assert "dropped:thinking" in r.headers["x-gateway-adapted-params"]
        assert "output_config.format->response_format" in r.headers["x-gateway-adapted-params"]


def test_anthropic_auth_and_error_envelopes(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-chat"])
    upstream.push_json(content="ok", model="local-chat")
    upstream.push_json(content="ok2", model="local-chat")
    app = _anthropic_app(tmp_path, upstream, api_key="secret-token", warm_on_startup=False, retry_after_s=4)

    with TestClient(app) as client:
        # Missing auth returns Anthropic-shaped 401.
        r_unauth = client.post(
            "/v1/messages",
            json={"model": "claude-opus-4-8", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_unauth.status_code == 401
        assert r_unauth.json()["type"] == "error"
        assert r_unauth.json()["error"]["type"] == "authentication_error"

        # Before warm-up returns Anthropic-shaped 503 with Retry-After.
        r_503 = client.post(
            "/v1/messages",
            headers={"x-api-key": "secret-token"},
            json={"model": "claude-opus-4-8", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_503.status_code == 503
        assert r_503.headers["retry-after"] == "4"
        assert r_503.json()["type"] == "error"

        assert client.post("/admin/warm", headers={"Authorization": "Bearer secret-token"}).status_code == 200

        # Both x-api-key and Bearer auth succeed.
        r_ok1 = client.post(
            "/v1/messages",
            headers={"x-api-key": "secret-token"},
            json={"model": "claude-opus-4-8", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_ok1.status_code == 200
        r_ok2 = client.post(
            "/v1/messages",
            headers={"Authorization": "Bearer secret-token"},
            json={"model": "claude-opus-4-8", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_ok2.status_code == 200

        # Unsupported stream/field/content block returns Anthropic-shaped 400.
        for bad_payload in (
            {"model": "claude-opus-4-8", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            {"model": "claude-opus-4-8", "max_tokens": 16, "tools": [], "messages": [{"role": "user", "content": "hi"}]},
            {"model": "claude-opus-4-8", "messages": [{"role": "user", "content": "hi"}]},
            {
                "model": "claude-opus-4-8",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}],
            },
        ):
            r_bad = client.post("/v1/messages", headers={"x-api-key": "secret-token"}, json=bad_payload)
            assert r_bad.status_code == 400
            err = r_bad.json()
            assert err["type"] == "error"
            assert err["error"]["type"] == "invalid_request_error"
