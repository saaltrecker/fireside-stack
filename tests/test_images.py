"""Tests for POST /v1/images/generations (501 by default; OpenAI shape when configured)."""
from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient

from gateway.engines.fakes import FakeImageEngine
from tests.conftest import build_app


def test_images_returns_501_when_unconfigured(tmp_path: Path) -> None:
    app = build_app(tmp_path)  # images engine is None by default
    with TestClient(app) as client:
        r = client.post("/v1/images/generations", json={"prompt": "A town square"})
        assert r.status_code == 501
        err = r.json()["error"]
        assert err["code"] == "engine_not_configured"
        assert "workstation" in err["message"].lower()


def test_images_when_explicitly_configured(tmp_path: Path) -> None:
    app_cold = build_app(
        tmp_path / "cold",
        engines={"images": FakeImageEngine()},
        warm_on_startup=False,
        retry_after_s=5,
    )
    with TestClient(app_cold) as client:
        r_cold = client.post("/v1/images/generations", json={"prompt": "A town square"})
        assert r_cold.status_code == 503
        assert r_cold.headers["retry-after"] == "5"

        assert client.post("/admin/warm", json={"jobs": ["images"]}).status_code == 200

        r_ok = client.post(
            "/v1/images/generations",
            json={"prompt": "A town square", "n": 2, "size": "512x512", "response_format": "b64_json"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["model"] == "fake-image-1"
        assert len(body["data"]) == 2
        png_bytes = base64.b64decode(body["data"][0]["b64_json"])
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

        r_bad_size = client.post(
            "/v1/images/generations",
            json={"prompt": "A town square", "size": "100x100"},
        )
        assert r_bad_size.status_code == 400

        r_empty_size = client.post(
            "/v1/images/generations",
            json={"prompt": "A town square", "size": ""},
        )
        assert r_empty_size.status_code == 400

        r_unknown = client.post(
            "/v1/images/generations",
            json={"prompt": "A town square", "quality": "hd"},
        )
        assert r_unknown.status_code == 400
        assert r_unknown.json()["error"]["code"] == "unsupported_field"
