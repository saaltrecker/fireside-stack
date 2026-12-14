"""Verify the reviewer demo with no weights and no external network."""
import json

import httpx
import pytest

from examples import table


def test_offline_demo_preserves_sources_and_rejects_lost_dissent(tmp_path):
    good = table.run(tmp_path)
    assert good["mode"] == "scripted" and not good["errors"]
    assert {r["id"]: r["source"] for r in good["responses"]} == table.TURNS
    assert table.run(tmp_path, drop_objection=True)["errors"] == ["missing S5 (oppose)"]
    log = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "scripted-example" in log
    assert all(text not in log for text in [*table.TURNS.values(), table.PROPOSAL])


def test_duplicate_invented_and_misclassified_positions_are_rejected():
    rows = [{"id": s, "stance": stance} for s, stance in table.EXPECTED.items()]
    rows[2]["stance"] = "support"
    rows += [rows[1], {"id": "S6", "stance": "support"}]
    assert table.check(rows) == [
        "S3 expected conditional, got support", "duplicate source S2", "unknown source S6"
    ]


def test_local_mode_takes_answer_from_configured_server(tmp_path, monkeypatch):
    requests = []

    async def send(self, request, **kwargs):
        requests.append(request)
        assert request.url.host == "127.0.0.1" and request.url.port == 1234
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "our-model"}]}, request=request)
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "our-model"
        if "x-gateway-warmup" not in request.headers:
            turns = json.loads(body["messages"][-1]["content"])
            assert turns == {"proposal": table.PROPOSAL, "turns": table.TURNS}
            assert body["response_format"]["type"] == "json_schema"
        result = {"positions": [{"id": "S5", "stance": "support"}]}
        return httpx.Response(200, request=request, json={
            "id": "test", "model": "our-model", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(result)}}],
        })

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    report = table.run(tmp_path, model="our-model", port=1234)
    assert requests and report["mode"] == "local-server"
    assert "S5 expected oppose, got support" in report["errors"]
    assert len(report["errors"]) == 5


@pytest.mark.parametrize("args", [{"port": 0}, {"model": "  "}, {"model": "local", "drop_objection": True}])
def test_invalid_local_configuration_fails_before_network(tmp_path, args):
    with pytest.raises(ValueError):
        table.run(tmp_path, **args)
