"""Tests for /healthz, /status, /admin/warm, optional bearer auth, re-warm, and call-log guarantees."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from gateway.app import create_app
from gateway.config import Settings
from gateway.engines.base import BaseEngine, EngineHealth
from gateway.engines.fakes import FakePIIEngine
from tests.conftest import build_app, make_fake_engines, ws_expect_close, ws_receive_json


class _FlakyProbeEngine(BaseEngine):
    """Engine whose health probe and warm-up can be toggled at runtime."""

    def __init__(self, *, fail_error: str = "warm failed") -> None:
        self.probe_calls = 0
        self.warm_calls = 0
        self.healthy = True
        self.fail_warm = False
        self.fail_error = fail_error
        self.warm_succeeded_event = threading.Event()

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        self.warm_calls += 1
        if self.fail_warm:
            raise RuntimeError(self.fail_error)
        self.warm_succeeded_event.set()

    async def health(self, timeout_s: float) -> EngineHealth:
        self.probe_calls += 1
        if not self.healthy:
            return EngineHealth(healthy=False, model=None, error="probe failed")
        return EngineHealth(healthy=True, model="probe-model-1")


def test_healthz_and_status_reports_fake_not_configured_and_live_probe(tmp_path: Path) -> None:
    flaky = _FlakyProbeEngine()
    engines = make_fake_engines(chat=flaky, images=None)
    app = build_app(tmp_path, engines=engines, warm_on_startup=False)

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/healthz").json() == {"status": "alive"}

        # Before warm-up: configured fake engines are NOT available yet, and /status probes them live.
        s1 = client.get("/status")
        assert s1.status_code == 200
        jobs1 = s1.json()["jobs"]
        assert flaky.probe_calls == 1
        assert jobs1["chat"]["engine"] == "fake engine"
        assert jobs1["chat"]["fake"] is True
        assert jobs1["chat"]["warmed"] is False
        assert jobs1["chat"]["available"] is False
        assert jobs1["images"]["configured"] is False
        assert jobs1["images"]["engine"] == "not configured"
        assert jobs1["images"]["available"] is False

        # Warm all configured jobs.
        w = client.post("/admin/warm")
        assert w.status_code == 200

        s2 = client.get("/status")
        assert s2.status_code == 200
        jobs2 = s2.json()["jobs"]
        assert flaky.probe_calls == 2
        assert jobs2["chat"]["available"] is True
        assert jobs2["chat"]["model"] == "probe-model-1"
        assert jobs2["chat"]["checked_at"] is not None
        assert "deadline_s" in jobs2["chat"]["limits"]

        # If the engine stops answering health probes, /status must stop reporting available immediately.
        flaky.healthy = False
        s3 = client.get("/status")
        assert s3.status_code == 200
        jobs3 = s3.json()["jobs"]
        assert flaky.probe_calls == 3
        assert jobs3["chat"]["probe_ok"] is False
        assert jobs3["chat"]["available"] is False
        assert jobs3["chat"]["error"] == "probe failed"


def test_admin_warm_errors_unknown_job_and_preserves_warmed_engine(tmp_path: Path) -> None:
    flaky = _FlakyProbeEngine()
    flaky.fail_warm = True
    app = build_app(tmp_path, engines={"chat": flaky}, warm_on_startup=False)

    with TestClient(app) as client:
        r_bad = client.post("/admin/warm", json={"jobs": ["unknown_job"]})
        assert r_bad.status_code == 400

        r_extra = client.post("/admin/warm", json={"unknown": True})
        assert r_extra.status_code == 400
        assert r_extra.json()["error"]["code"] == "unsupported_field"

        r_fail = client.post("/admin/warm", json={"jobs": ["chat"]})
        assert r_fail.status_code == 503
        assert r_fail.json()["jobs"]["chat"]["warmed"] is False
        assert "warm failed" in r_fail.json()["jobs"]["chat"]["error"]

        # Succeed once, then fail a manual re-warm: engine stays warmed and serving.
        flaky.fail_warm = False
        assert client.post("/admin/warm", json={"jobs": ["chat"]}).status_code == 200
        flaky.fail_warm = True
        r_rewarm_fail = client.post("/admin/warm", json={"jobs": ["chat"]})
        assert r_rewarm_fail.status_code == 503
        assert r_rewarm_fail.json()["jobs"]["chat"]["warmed"] is True
        assert r_rewarm_fail.json()["jobs"]["chat"]["error"] is not None


def test_background_rewarm_recovers_startup_failure_and_hides_raw_paths(tmp_path: Path) -> None:
    flaky = _FlakyProbeEngine(fail_error="cannot read /var/private/model-weights.gguf")
    flaky.fail_warm = True
    app = build_app(
        tmp_path,
        engines={"chat": flaky},
        warm_on_startup=True,
        retry_after_s=1,
    )

    with TestClient(app) as client:
        # Immediately after failed startup warm-up: 503 hides local paths and advertises background retry.
        r_503 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r_503.status_code == 503
        assert r_503.headers["retry-after"] == "1"
        assert "/var/private" not in r_503.text
        assert "automatic warm-up retry is active" in r_503.json()["error"]["message"].lower()

        # Allow the background re-warm loop to succeed.
        flaky.fail_warm = False
        assert flaky.warm_succeeded_event.wait(timeout=5.0)
        # warm() sets the event right before warm_job flips slot.warmed=True; wait briefly for that transition.
        s = {}
        for _ in range(50):
            s = client.get("/status").json()
            if s["jobs"]["chat"]["warmed"]:
                break
            time.sleep(0.01)
        assert s["jobs"]["chat"]["warmed"] is True
        assert s["jobs"]["chat"]["available"] is True


def test_optional_bearer_auth_docs_disabled_and_all_http_calls_logged(tmp_path: Path) -> None:
    app = build_app(tmp_path, api_key="secret-local-token")
    headers = {"Authorization": "Bearer secret-local-token"}

    with TestClient(app) as client:
        # Built-in FastAPI docs/OpenAPI routes are disabled so they never bypass auth or load public CDN scripts.
        for disabled_path in ("/docs", "/redoc", "/openapi.json"):
            r_dis = client.get(disabled_path)
            assert r_dis.status_code == 404
            assert "error" in r_dis.json()

        # Unknown routes use the matching gateway error shape (OpenAI vs flat).
        r_404_openai = client.get("/v1/unknown-route", headers=headers)
        assert r_404_openai.status_code == 404
        assert r_404_openai.json()["error"]["code"] == "http_404"

        r_404_flat = client.get("/v1/pii/unknown-route", headers=headers)
        assert r_404_flat.status_code == 404
        assert r_404_flat.json()["code"] == "http_404"

        # /healthz stays unauthenticated for liveness probes and is not written to calls.jsonl.
        assert client.get("/healthz").status_code == 200

        # Missing or wrong token returns 401 with WWW-Authenticate: Bearer.
        r_no_auth = client.get("/status")
        assert r_no_auth.status_code == 401
        assert r_no_auth.headers["www-authenticate"] == "Bearer"

        r_wrong = client.post(
            "/v1/pii/analyze",
            json={"text": "Anna Schmidt", "language": "de"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert r_wrong.status_code == 401
        assert r_wrong.json()["code"] == "unauthorized"

        # Valid token succeeds.
        r_ok = client.get("/status", headers=headers)
        assert r_ok.status_code == 200
        assert r_ok.json()["auth_enabled"] is True

        # WebSocket rejects missing token with close code 1008 in TestClient.
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/v1/realtime/transcription"):
                pass
        assert exc_info.value.code == 1008

        # WebSocket accepts valid bearer token.
        with client.websocket_connect("/v1/realtime/transcription", headers=headers) as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
            ws.send_json({"type": "session.stop"})
            assert ws_receive_json(ws)["type"] == "session.closed"
            assert ws_expect_close(ws) == 1000

    log_records = [
        json.loads(line)
        for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # 3 disabled docs 404s + 2 unknown-route 404s + 2 HTTP 401s + 1 /status 200 + 2 WS sessions = 10; 0 for /healthz.
    assert len(log_records) == 10
    assert any(r["status_code"] == 401 and r["outcome"] == "unauthorized" for r in log_records)
    assert any(r["job"] == "status" and r["status_code"] == 200 for r in log_records)


def test_call_log_contains_metadata_only(tmp_path: Path) -> None:
    app = build_app(tmp_path, engines={"pii": FakePIIEngine()})
    with TestClient(app, client=("203.0.113.7", 1234)) as client:
        r = client.post(
            "/v1/pii/analyze",
            json={"text": "SensitiveName Anna Schmidt 192.168.1.99", "language": "de"},
        )
        assert r.status_code == 200

    log_lines = (tmp_path / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 1
    rec = json.loads(log_lines[0])
    assert set(rec.keys()) == {"ts", "job", "engine", "sizes", "duration_ms", "outcome", "status_code"}
    assert rec["job"] == "pii"
    assert rec["engine"] == "fake engine"
    assert rec["outcome"] == "ok"
    assert rec["status_code"] == 200
    assert rec["sizes"]["input_chars"] == len("SensitiveName Anna Schmidt 192.168.1.99")
    raw_line = log_lines[0]
    assert "SensitiveName" not in raw_line
    assert "Anna Schmidt" not in raw_line
    assert "192.168.1.99" not in raw_line
    assert "203.0.113.7" not in raw_line
    assert "testclient" not in raw_line


def test_settings_from_env_smoke_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FS_ENGINES", "fake")
    monkeypatch.setenv("FS_DATA_DIR", str(tmp_path / "envdata"))
    monkeypatch.setenv("FS_LOG_PATH", "")
    monkeypatch.setenv("FS_WARM_ON_STARTUP", "true")
    monkeypatch.delenv("FS_API_KEY", raising=False)

    app = create_app()
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        st = client.get("/status")
        assert st.status_code == 200
        assert st.json()["status"] == "ok"
        r_pii = client.post("/v1/pii/analyze", json={"text": "Anna Schmidt", "language": "de"})
        assert r_pii.status_code == 200

    # Non-ASCII FS_API_KEY and non-finite numeric env vars must fail fast on startup.
    monkeypatch.setenv("FS_API_KEY", "bad-key-\u00e9")
    with pytest.raises(ValueError, match="FS_API_KEY"):
        Settings.from_env()
    monkeypatch.delenv("FS_API_KEY", raising=False)

    monkeypatch.setenv("FS_CHAT_DEADLINE_S", "nan")
    with pytest.raises(ValueError, match="FS_CHAT_DEADLINE_S"):
        Settings.from_env()


def test_client_disconnect_during_body_upload_logged_as_cancelled_499(tmp_path: Path) -> None:
    """Client aborts during JSON, form-urlencoded, and multipart uploads must log cancelled/499, never 500."""
    app = build_app(tmp_path)

    async def _send_aborted_upload(path: str, content_type: bytes, partial_body: bytes) -> int:
        sent_first = False
        status_seen = 0

        async def _receive() -> dict[str, Any]:
            nonlocal sent_first
            if not sent_first:
                sent_first = True
                return {"type": "http.request", "body": partial_body, "more_body": True}
            return {"type": "http.disconnect"}

        async def _send(message: dict[str, Any]) -> None:
            nonlocal status_seen
            if message["type"] == "http.response.start":
                status_seen = int(message["status"])

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": [(b"content-type", content_type)],
            "state": {},
        }
        await app(scope, _receive, _send)
        return status_seen

    async def _run_all() -> list[int]:
        await app.state.registry.warm_all(timeout_s=2.0)
        try:
            s_json = await _send_aborted_upload("/v1/chat/completions", b"application/json", b'{"messages":')
            s_form = await _send_aborted_upload(
                "/v1/translate", b"application/x-www-form-urlencoded", b"q=hello&target="
            )
            s_mp = await _send_aborted_upload(
                "/v1/audio/transcriptions",
                b"multipart/form-data; boundary=abc",
                b'--abc\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\npartial',
            )
            return [s_json, s_form, s_mp]
        finally:
            await app.state.registry.close_all()

    statuses = asyncio.run(_run_all())
    assert statuses == [499, 499, 499]
    records = [
        json.loads(line)
        for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 3
    for rec in records:
        assert rec["outcome"] == "cancelled"
        assert rec["status_code"] == 499
        assert rec["error_code"] == "client_disconnected"


def test_watchdog_prints_traceback_under_default_capture(tmp_path: Path) -> None:
    """Under pytest's default fd capture, the watchdog must write thread tracebacks to real stderr."""
    hang_test = tmp_path / "test_hang_probe.py"
    hang_test.write_text(
        "import time\n\ndef test_intentional_hang():\n    time.sleep(5)\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith("FS_")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["FS_TEST_TIMEOUT_S"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:anyio",
            "-p",
            "no:asyncio",
            "-p",
            "no:cov",
            "-p",
            "no:httpx",
            "-p",
            "no:faker",
            "-p",
            "no:langsmith",
            "-p",
            "no:locust",
            "-p",
            "tests.conftest",
            str(hang_test),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode != 0
    assert "Timeout" in proc.stderr, f"Expected watchdog timeout header on stderr, got: {proc.stderr!r}"
    assert "test_intentional_hang" in proc.stderr, f"Expected hanging test frame on stderr, got: {proc.stderr!r}"
