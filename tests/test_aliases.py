"""Tests for configurable model-name aliases and alias call-log reporting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from gateway.config import Settings
from gateway.engines.chat_upstream import OpenAICompatibleChatEngine
from tests.conftest import build_app
from tests.fake_upstream import ScriptedUpstream


def _chat_app(
    tmp_path: Path,
    upstream: ScriptedUpstream,
    *,
    configured_model: str = "",
    **setting_overrides: Any,
):
    engine = OpenAICompatibleChatEngine(
        base_url=upstream.base_url,
        configured_model=configured_model,
        transport=upstream.transport(),
    )
    return build_app(tmp_path, engines={"chat": engine}, **setting_overrides)


def test_parse_model_aliases_env_formats_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FS_LLM_MODEL_ALIASES", '{"gpt-4o": "qwen3-local", "gpt-4o-mini": "*", "claude-opus-4-8": null}')
    cfg_json = Settings.from_env()
    assert cfg_json.llm_model_aliases == {
        "gpt-4o": "qwen3-local",
        "gpt-4o-mini": "*",
        "claude-opus-4-8": "",
    }

    monkeypatch.setenv("FS_LLM_MODEL_ALIASES", "gpt-4o=qwen3-local, claude-sonnet-5=* , llama3.1:8b=")
    cfg_csv = Settings.from_env()
    assert cfg_csv.llm_model_aliases == {
        "gpt-4o": "qwen3-local",
        "claude-sonnet-5": "*",
        "llama3.1:8b": "",
    }

    for bad in ('["not-an-object"]', "{bad-json", "gpt-4o-without-equals", "=target", '{"": "local"}'):
        monkeypatch.setenv("FS_LLM_MODEL_ALIASES", bad)
        with pytest.raises(ValueError):
            Settings.from_env()

    with pytest.raises(ValueError):
        Settings(llm_model_aliases={"bad\nkey": "local"})


def test_explicit_alias_routes_to_target_model_and_logs_requested_name(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["text-embedding-nomic", "local-large", "local-small"])
    upstream.push_json(content="Translated civic proposal", model="local-small")
    upstream.push_json(content="Default big model answer", model="local-large")
    app = _chat_app(
        tmp_path,
        upstream,
        configured_model="local-large",
        llm_model_aliases={
            "gpt-4o-mini": "local-small",
            "gpt-4o": "*",
        },
    )

    with TestClient(app) as client:
        # GET /v1/models lists upstream models plus configured aliases.
        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        models_by_id = {m["id"]: m["owned_by"] for m in r_models.json()["data"]}
        assert models_by_id["local-large"] == "local"
        assert models_by_id["local-small"] == "local"
        assert models_by_id["gpt-4o-mini"] == "alias"
        assert models_by_id["gpt-4o"] == "alias"

        # Explicit target overrides configured default when listed upstream.
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "SecretConsulPrompt1"}],
                "stream": False,
            },
        )
        assert r1.status_code == 200
        assert r1.json()["model"] == "local-small"
        assert upstream.requests[0]["model"] == "local-small"
        assert "model:gpt-4o-mini->local-small" in r1.headers["x-gateway-adapted-params"]

        # Wildcard alias routes to configured default model.
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "SecretPolisPrompt2"}],
                "stream": False,
            },
        )
        assert r2.status_code == 200
        assert r2.json()["model"] == "local-large"
        assert upstream.requests[1]["model"] == "local-large"
        assert "model:gpt-4o->local-large" in r2.headers["x-gateway-adapted-params"]

    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "SecretConsulPrompt1" not in log_text
    assert "SecretPolisPrompt2" not in log_text
    entries = [json.loads(line) for line in log_text.strip().splitlines()]
    chat_entries = [e for e in entries if e["job"] == "chat" and "input_chars" in e["sizes"]]
    assert len(chat_entries) == 2
    assert chat_entries[0]["requested_model"] == "gpt-4o-mini"
    assert chat_entries[0]["model"] == "local-small"
    assert chat_entries[0]["aliased"] is True
    assert chat_entries[1]["requested_model"] == "gpt-4o"
    assert chat_entries[1]["model"] == "local-large"
    assert chat_entries[1]["aliased"] is True


def test_direct_local_model_not_marked_aliased_while_stream_and_error_aliases_are_logged(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-main"])
    upstream.push_json(content="Direct reply", model="local-main")
    upstream.push_stream(
        [
            {
                "id": "chatcmpl-s1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "local-main",
                "choices": [{"index": 0, "delta": {"content": "Streamed"}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-s1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "local-main",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        ]
    )
    upstream.push_json(status_code=500, raw_body={"error": {"message": "backend exploded"}})

    app = _chat_app(tmp_path, upstream, llm_model_aliases={"gpt-4o": "local-main"})

    with TestClient(app) as client:
        r_direct = client.post(
            "/v1/chat/completions",
            json={"model": "local-main", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_direct.status_code == 200
        assert "x-gateway-adapted-params" not in r_direct.headers

        r_stream = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r_stream.status_code == 200
        assert "model:gpt-4o->local-main" in r_stream.headers["x-gateway-adapted-params"]

        r_err = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_err.status_code == 502

    entries = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()]
    assert len(entries) == 3

    # Direct local model call is not marked aliased.
    assert entries[0]["model"] == "local-main"
    assert "requested_model" not in entries[0]
    assert "aliased" not in entries[0]

    # Streamed aliased call logs requested_model and aliased=True.
    assert entries[1]["model"] == "local-main"
    assert entries[1]["requested_model"] == "gpt-4o"
    assert entries[1]["aliased"] is True

    # Failed aliased call still logs requested_model and aliased=True.
    assert entries[2]["outcome"] == "error"
    assert entries[2]["model"] == "local-main"
    assert entries[2]["requested_model"] == "gpt-4o"
    assert entries[2]["aliased"] is True


def test_responses_endpoint_uses_aliases_and_logs_requested_model(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["local-main", "local-fast"])
    upstream.push_json(content="Responses reply", model="local-fast")
    app = _chat_app(
        tmp_path,
        upstream,
        configured_model="local-main",
        llm_model_aliases={"gpt-4o-mini": "local-fast"},
    )

    with TestClient(app) as client:
        r = client.post(
            "/v1/responses",
            json={"model": "gpt-4o-mini", "input": "Summarize the meeting."},
        )
        assert r.status_code == 200
        assert r.json()["model"] == "local-fast"
        assert "model:gpt-4o-mini->local-fast" in r.headers["x-gateway-adapted-params"]

    entry = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert entry["job"] == "responses"
    assert entry["model"] == "local-fast"
    assert entry["requested_model"] == "gpt-4o-mini"
    assert entry["aliased"] is True
