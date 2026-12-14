"""Tests for POST /api/chat and GET /api/tags (minimal Ollama endpoints for Pol.is topic naming)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from gateway.engines.chat_upstream import OpenAICompatibleChatEngine
from tests.conftest import build_app
from tests.fake_upstream import ScriptedUpstream


def _ollama_app(tmp_path: Path, upstream: ScriptedUpstream, **setting_overrides: Any):
    engine = OpenAICompatibleChatEngine(
        base_url=upstream.base_url,
        transport=upstream.transport(),
    )
    return build_app(tmp_path, engines={"chat": engine}, **setting_overrides)


def test_api_tags_lists_local_models_and_aliases_in_compact_json(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["text-embedding-nomic", "qwen3-local"])
    app = _ollama_app(
        tmp_path,
        upstream,
        llm_model_aliases={"llama3.1:8b": "qwen3-local"},
    )

    with TestClient(app) as client:
        r = client.get("/api/tags")
        assert r.status_code == 200
        # delphi/scripts/setup_ollama.sh greps raw bytes for '"name":"<OLLAMA_MODEL>"'.
        assert '"name":"llama3.1:8b"' in r.text
        data = r.json()
        names = [m["name"] for m in data["models"]]
        models = [m["model"] for m in data["models"]]
        assert names == ["qwen3-local", "llama3.1:8b"]
        assert models == ["qwen3-local", "llama3.1:8b"]
        assert "text-embedding-nomic" not in names
        for entry in data["models"]:
            assert isinstance(entry["modified_at"], str)
            assert entry["size"] == 0


def test_api_chat_polis_topic_naming_shape_drops_empty_system_strips_reasoning_and_logs(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["qwen3-local"])
    upstream.push_json(
        content='<think>Pick a 3-5 word label</think>\n"Public Transit Funding"',
        model="qwen3-local",
        usage={"prompt_tokens": 88, "completion_tokens": 9, "total_tokens": 97},
    )
    app = _ollama_app(
        tmp_path,
        upstream,
        llm_model_aliases={"llama3.1:8b": "qwen3-local"},
    )

    with TestClient(app) as client:
        r = client.post(
            "/api/chat",
            json={
                "model": "llama3.1:8b",
                "tools": [],  # ollama-python 0.6.1 includes this even with no tools requested
                "messages": [
                    {"role": "system"},
                    {"role": "user", "content": "SecretTopicClusterComments123"},
                ],
                "stream": False,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["model"] == "qwen3-local"
        assert body["done"] is True
        assert body["done_reason"] == "stop"
        assert body["message"] == {"role": "assistant", "content": '"Public Transit Funding"'}
        assert body["prompt_eval_count"] == 88
        assert body["eval_count"] == 9
        assert isinstance(body["created_at"], str)

        adapted = r.headers["x-gateway-adapted-params"]
        assert "dropped:empty_system_message" in adapted
        assert "model:llama3.1:8b->qwen3-local" in adapted

        sent = upstream.requests[0]
        assert sent["model"] == "qwen3-local"
        assert sent["messages"] == [{"role": "user", "content": "SecretTopicClusterComments123"}]
        assert sent["stream"] is False
        assert "tools" not in sent

    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "SecretTopicClusterComments123" not in log_text
    assert "Public Transit Funding" not in log_text
    entry = json.loads(log_text.strip().splitlines()[-1])
    assert entry["job"] == "ollama"
    assert entry["model"] == "qwen3-local"
    assert entry["requested_model"] == "llama3.1:8b"
    assert entry["aliased"] is True
    assert entry["outcome"] == "ok"
    assert entry["sizes"]["prompt_tokens"] == 88
    assert entry["sizes"]["completion_tokens"] == 9


def test_api_chat_options_json_schema_format_and_length_reason(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["qwen3-local"])
    # First output fails schema check; retry succeeds.
    upstream.push_json(content="bad", model="qwen3-local")
    upstream.push_json(content='{"label":"Clean Energy"}', model="qwen3-local", finish_reason="length")
    app = _ollama_app(tmp_path, upstream, llm_model_aliases={"llama3": "qwen3-local"})

    schema = {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
        "additionalProperties": False,
    }

    with TestClient(app) as client:
        r = client.post(
            "/api/chat",
            json={
                "model": "llama3",
                "messages": [{"role": "user", "content": "Label this topic."}],
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "num_predict": 32,
                    "stop": "\n",
                    "seed": 42,
                    "num_ctx": 4096,
                },
                "format": schema,
                "keep_alive": "5m",
                "think": False,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["done_reason"] == "length"
        assert json.loads(body["message"]["content"]) == {"label": "Clean Energy"}
        assert len(upstream.requests) == 2

        sent = upstream.requests[0]
        assert sent["temperature"] == 0.2
        assert sent["top_p"] == 0.9
        assert sent["max_tokens"] == 32
        assert sent["stop"] == ["\n"]
        assert sent["seed"] == 42
        assert sent["response_format"]["type"] == "json_schema"

        adapted = r.headers["x-gateway-adapted-params"]
        assert "options.num_predict->max_tokens" in adapted
        assert "dropped:options.num_ctx" in adapted
        assert "format:json_schema->response_format" in adapted
        assert "dropped:keep_alive" in adapted
        assert "dropped:think" in adapted


def test_api_ollama_auth_warmup_and_flat_errors(tmp_path: Path) -> None:
    upstream = ScriptedUpstream(models=["qwen3-local"])
    upstream.push_json(content="ok", model="qwen3-local")
    app = _ollama_app(tmp_path, upstream, api_key="ollama-secret", warm_on_startup=False, retry_after_s=3)

    with TestClient(app) as client:
        # Missing bearer token returns flat 401.
        r_401 = client.get("/api/tags")
        assert r_401.status_code == 401
        assert isinstance(r_401.json()["error"], str)

        auth = {"Authorization": "Bearer ollama-secret"}
        # Before warm-up returns flat 503 with Retry-After.
        r_503 = client.get("/api/tags", headers=auth)
        assert r_503.status_code == 503
        assert r_503.headers["retry-after"] == "3"
        assert isinstance(r_503.json()["error"], str)

        assert client.post("/admin/warm", headers=auth).status_code == 200

        # Valid call succeeds with Bearer auth.
        r_ok = client.post(
            "/api/chat",
            headers=auth,
            json={"model": "qwen3-local", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert r_ok.status_code == 200

        # Streaming, unknown fields, tools, images, and empty messages return flat 400.
        for bad_payload in (
            {"model": "qwen3-local", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            {"model": "qwen3-local", "messages": [{"role": "user", "content": "hi"}], "tools": [{}]},
            {"model": "qwen3-local", "messages": [{"role": "user", "content": "hi"}], "tools": {}},
            {"model": "qwen3-local", "messages": [{"role": "user", "content": "hi", "images": ["abc"]}]},
            {"model": "qwen3-local", "messages": [{"role": "system", "content": ""}]},
            {"messages": [{"role": "user", "content": "hi"}]},
        ):
            r_bad = client.post("/api/chat", headers=auth, json=bad_payload)
            assert r_bad.status_code == 400
            err = r_bad.json()
            assert isinstance(err["error"], str)
            assert isinstance(err["code"], str)
