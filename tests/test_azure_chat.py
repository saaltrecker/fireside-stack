"""Exercise Azure Chat Completions through the same local gateway as OpenAI Chat."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from tests.fake_upstream import ScriptedUpstream
from tests.test_chat import _chat_app


AZURE_PATH = "/openai/deployments/fireside-local/chat/completions"
VERSION = "2024-10-01-preview"
API_KEY = "fictional-local-gateway-key"
HEADERS = {"api-key": API_KEY}
MESSAGES = [{"role": "user", "content": "Fictional question about a bus stop."}]


def _app(tmp_path: Path, *, target: str = "local-test-llm", api_key: str = API_KEY):
    upstream = ScriptedUpstream(models=["local-test-llm", "second-local-model"])
    app = _chat_app(tmp_path, upstream, api_key=api_key,
                    llm_model_aliases={"fireside-local": target, "second-deployment": "second-local-model"})
    return app, upstream


def _calls(tmp_path: Path):
    return [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]


def test_azure_routes_to_local_alias_and_preserves_chat_adaptation_and_logging(tmp_path: Path) -> None:
    app, upstream = _app(tmp_path)
    upstream.push_json(content="Fictional completion only.", model="local-test-llm")
    with TestClient(app) as client:
        response = client.post(AZURE_PATH, params={"api-version": VERSION}, headers=HEADERS, json={
            "model": "fireside-local", "messages": [{"role": "developer", "content": "Fictional instructions."}, *MESSAGES],
            "max_completion_tokens": 240, "reasoning_effort": "low", "verbosity": "low", "seed": 42,
            "prompt_cache_key": "fictional-cache-key",
        })
    assert response.status_code == 200
    assert response.json()["model"] == "local-test-llm"
    assert response.json()["choices"][0]["message"]["content"] == "Fictional completion only."
    assert set(response.headers["x-gateway-adapted-params"].split(",")) == {
        "model:fireside-local->local-test-llm", "max_completion_tokens->max_tokens", "role:developer->system",
        "dropped:prompt_cache_key", "dropped:verbosity",
    }
    assert upstream.requests == [{
        "model": "local-test-llm", "messages": [{"role": "system", "content": "Fictional instructions."}, *MESSAGES],
        "max_tokens": 240, "reasoning_effort": "low", "seed": 42, "stream": False,
    }]
    [entry] = _calls(tmp_path)
    assert (entry["job"], entry["requested_model"], entry["model"], entry["aliased"], entry["outcome"]) == (
        "chat", "fireside-local", "local-test-llm", True, "ok",
    )
    log = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    for private_string in (API_KEY, VERSION, MESSAGES[0]["content"], "Fictional instructions.", "Fictional completion only."):
        assert private_string not in log


@pytest.mark.parametrize("headers", [{}, {"api-key": "wrong"}, {"x-api-key": API_KEY},
                                     {"authorization": f"Bearer {API_KEY}"},
                                     {"api-key": "wrong", "authorization": f"Bearer {API_KEY}"},
                                     [("api-key", API_KEY), ("api-key", API_KEY)]])
def test_azure_requires_one_matching_api_key_and_never_touches_upstream(tmp_path: Path, headers) -> None:
    app, upstream = _app(tmp_path)
    with TestClient(app) as client:
        response = client.post(AZURE_PATH, params={"api-version": VERSION}, headers=headers, json={"messages": MESSAGES})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "ApiKey"
    assert response.json()["error"]["code"] == "unauthorized"
    assert upstream.requests == []
    [entry] = _calls(tmp_path)
    assert (entry["job"], entry["status_code"], entry["outcome"]) == ("chat", 401, "unauthorized")


def test_azure_header_does_not_change_standard_auth_and_empty_key_keeps_local_mode(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)
    with TestClient(app) as client:
        bad = client.post("/v1/chat/completions", headers=HEADERS, json={"messages": MESSAGES})
        ok = client.post("/v1/chat/completions", headers={"authorization": f"Bearer {API_KEY}"},
                         json={"messages": MESSAGES})
    assert bad.status_code == 401 and bad.headers["www-authenticate"] == "Bearer"
    assert ok.status_code == 200
    no_auth, _ = _app(tmp_path / "local", api_key="", target="*")
    with TestClient(no_auth) as client:
        response = client.post(AZURE_PATH, params={"api-version": "2024-10-21"}, json={"messages": MESSAGES})
    assert response.status_code == 200


@pytest.mark.parametrize("deployment,query,body,status,code", [
    ("unknown", f"api-version={VERSION}", {}, 404, "DeploymentNotFound"),
    ("fireside%5Clocal", f"api-version={VERSION}", {}, 400, "invalid_deployment"),
    ("fireside%2Flocal", f"api-version={VERSION}", {}, 404, "http_404"),
    ("fireside-local", "", {}, 400, "invalid_api_version"),
    ("fireside-local", "api-version=unknown", {}, 400, "invalid_api_version"),
    ("fireside-local", f"api-version={VERSION}&api-version={VERSION}", {}, 400, "invalid_api_version"),
    ("fireside-local", f"api-version={VERSION}", {"model": "second-deployment"}, 400, "deployment_model_mismatch"),
    ("fireside-local", f"api-version={VERSION}", {"model": None}, 400, "deployment_model_mismatch"),
])
def test_azure_rejects_bad_deployment_revision_and_model_before_upstream(
    tmp_path: Path, deployment, query, body, status, code,
) -> None:
    app, upstream = _app(tmp_path)
    with TestClient(app) as client:
        response = client.post(f"/openai/deployments/{deployment}/chat/completions?{query}",
                               headers=HEADERS, json={"messages": MESSAGES, **body})
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert upstream.requests == []
    assert len(_calls(tmp_path)) == 1


def test_azure_explicit_missing_alias_target_never_falls_back_to_different_model(tmp_path: Path) -> None:
    app, upstream = _app(tmp_path, target="missing-local-model")
    with TestClient(app) as client:
        for stream in (False, True):
            response = client.post(AZURE_PATH, params={"api-version": VERSION}, headers=HEADERS,
                                   json={"messages": MESSAGES, "stream": stream})
            assert response.status_code == 404
            assert response.json()["error"]["code"] == "DeploymentNotFound"
    assert upstream.requests == []


def test_azure_streams_and_excludes_reasoning_from_content(tmp_path: Path) -> None:
    app, upstream = _app(tmp_path)
    upstream.push_stream([{"id": "fixture", "object": "chat.completion.chunk", "model": "local-test-llm",
                           "choices": [{"index": 0, "delta": {"content": "<think>private</think>Bus stop."},
                                        "finish_reason": "stop"}]}])
    with TestClient(app) as client:
        response = client.post(AZURE_PATH, params={"api-version": VERSION}, headers=HEADERS,
                               json={"messages": MESSAGES, "stream": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in response.text
    data = json.loads(response.text.splitlines()[0].removeprefix("data: "))
    assert data["choices"][0]["delta"]["content"] == "Bus stop."
    assert _calls(tmp_path)[0]["outcome"] == "ok"


def test_unmodified_native_async_azure_sdk_with_real_auth_path_and_request_shape(tmp_path: Path) -> None:
    sdk = pytest.importorskip("openai")
    app, upstream = _app(tmp_path)
    upstream.push_json(content="Fictional SDK response.", model="local-test-llm")
    seen = []

    async def record_request(request: httpx.Request) -> None:
        seen.append((request.method, request.url.path, request.url.params.get("api-version"),
                     request.headers.get("api-key") == API_KEY))

    async def check() -> None:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), trust_env=False,
                                         event_hooks={"request": [record_request]}) as http:
                async with sdk.AsyncAzureOpenAI(azure_endpoint="http://127.0.0.1:57833", api_key=API_KEY,
                                               api_version=VERSION, max_retries=0, http_client=http) as client:
                    result = await client.chat.completions.create(
                        model="fireside-local", messages=MESSAGES, max_completion_tokens=120, reasoning_effort="low",
                        seed=0, extra_body={"verbosity": "low", "prompt_cache_key": "fictional-cache-key"},
                    )
                    assert result.choices[0].message.content == "Fictional SDK response."
                    assert result.model == "local-test-llm"

    asyncio.run(check())
    assert seen == [("POST", AZURE_PATH, VERSION, True)]
    assert upstream.requests[0]["seed"] == 0
    assert upstream.requests[0]["max_tokens"] == 120
