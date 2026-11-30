"""Tests for POST /v1/embeddings and GET /v1/embeddings/info."""
from __future__ import annotations

import base64
import math
import struct
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from gateway.engines.base import EmbeddingInfo
from gateway.engines.fakes import FakeEmbeddingEngine
from gateway.errors import InvalidRequestError, UpstreamUnavailableError
from gateway.routes.embeddings import TiktokenDecoder
from tests.conftest import build_app


class _DeterministicTestTokenDecoder:
    """Offline token decoder mapping fixed token IDs to text and recording requested model names."""

    def __init__(self, vocab: dict[int, str]) -> None:
        self._vocab = vocab
        self.requested_models: list[str] = []

    def decode(self, token_ids: list[int], model_name: str) -> str:
        self.requested_models.append(model_name)
        if model_name not in ("text-embedding-3-large", "text-embedding-3-small"):
            raise InvalidRequestError(f"Unknown tokenizer model: {model_name}", code="unknown_tokenizer_model")
        try:
            return "".join(self._vocab[t] for t in token_ids)
        except KeyError as exc:
            raise InvalidRequestError(f"Unknown token ID: {exc}", code="invalid_token_ids") from exc


class _NoInputTypeEmbeddingEngine(FakeEmbeddingEngine):
    def info(self) -> EmbeddingInfo:
        base = super().info()
        return EmbeddingInfo(
            model=base.model,
            dimensions=base.dimensions,
            supports_matryoshka=base.supports_matryoshka,
            min_dimensions=base.min_dimensions,
            max_input_tokens=base.max_input_tokens,
            supports_input_type=False,
        )


def test_embeddings_info_and_503_before_warmup(tmp_path: Path) -> None:
    eng = FakeEmbeddingEngine(model_name="fake-embed-64", dimensions=64, supports_matryoshka=True, min_dimensions=8)
    app = build_app(tmp_path, engines={"embeddings": eng}, warm_on_startup=False, retry_after_s=6)

    with TestClient(app) as client:
        r_info = client.get("/v1/embeddings/info")
        assert r_info.status_code == 503
        assert r_info.headers["retry-after"] == "6"

        r_emb = client.post("/v1/embeddings", json={"input": "hello"})
        assert r_emb.status_code == 503
        assert r_emb.headers["retry-after"] == "6"

        assert client.post("/admin/warm", json={"jobs": ["embeddings"]}).status_code == 200

        r_ok = client.get("/v1/embeddings/info")
        assert r_ok.status_code == 200
        info = r_ok.json()
        assert info["model"] == "fake-embed-64"
        assert info["engine"] == "fake engine"
        assert info["fake"] is True
        assert info["dimensions"] == 64
        assert info["supports_matryoshka"] is True
        assert isinstance(info["token_id_encodings"], list)


def test_base64_decodes_to_same_numbers_as_float_output(tmp_path: Path) -> None:
    eng = FakeEmbeddingEngine(dimensions=32)
    app = build_app(tmp_path, engines={"embeddings": eng})

    with TestClient(app) as client:
        r_float = client.post("/v1/embeddings", json={"input": "Bürgerversammlung", "encoding_format": "float"})
        r_b64 = client.post("/v1/embeddings", json={"input": "Bürgerversammlung", "encoding_format": "base64"})
        assert r_float.status_code == 200
        assert r_b64.status_code == 200

        float_vec = r_float.json()["data"][0]["embedding"]
        b64_str = r_b64.json()["data"][0]["embedding"]
        assert isinstance(float_vec, list) and len(float_vec) == 32
        assert isinstance(b64_str, str)

        raw_bytes = base64.b64decode(b64_str)
        assert len(raw_bytes) == 32 * 4
        decoded_vec = list(struct.unpack("<32f", raw_bytes))
        assert decoded_vec == float_vec


def test_token_id_input_gives_same_vector_as_decoded_text(tmp_path: Path) -> None:
    decoder = _DeterministicTestTokenDecoder({101: "Rad", 202: "wege", 303: " ausbauen"})
    eng = FakeEmbeddingEngine(dimensions=32)
    app = build_app(tmp_path, engines={"embeddings": eng}, token_decoder=decoder)

    with TestClient(app) as client:
        r_text = client.post(
            "/v1/embeddings",
            json={"model": "text-embedding-3-large", "input": "Radwege ausbauen"},
        )
        r_toks = client.post(
            "/v1/embeddings",
            json={"model": "text-embedding-3-large", "input": [101, 202, 303]},
        )
        r_batch = client.post(
            "/v1/embeddings",
            json={"model": "text-embedding-3-large", "input": [[101, 202, 303], [101, 202]]},
        )
        assert r_text.status_code == 200
        assert r_toks.status_code == 200
        assert r_batch.status_code == 200

        vec_text = r_text.json()["data"][0]["embedding"]
        vec_toks = r_toks.json()["data"][0]["embedding"]
        assert vec_toks == vec_text
        assert r_batch.json()["data"][0]["embedding"] == vec_text
        assert r_batch.json()["data"][1]["embedding"] != vec_text
        assert decoder.requested_models == [
            "text-embedding-3-large",
            "text-embedding-3-large",
            "text-embedding-3-large",
        ]
        assert "token_ids->text" in r_toks.headers["x-gateway-adapted-params"]


def test_tiktoken_decoder_offline_errors_and_download_guard(tmp_path: Path, monkeypatch) -> None:
    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir(parents=True, exist_ok=True)
    decoder = TiktokenDecoder(cache_dir=str(empty_cache))
    assert decoder.encoding_name_for_model("text-embedding-3-large") == "cl100k_base"
    assert decoder.encoding_name_for_model("nonexistent-model-xyz") is None

    # 1. Unknown model raises 400.
    try:
        decoder.decode([1, 2, 3], "nonexistent-model-xyz")
        raise AssertionError("Expected InvalidRequestError")
    except InvalidRequestError as exc:
        assert exc.status_code == 400
        assert exc.code == "unknown_tokenizer_model"

    # 2. Empty local cache with tiktoken importable exercises the download guard without touching requests.get.
    import requests
    import tiktoken.registry as tt_registry

    monkeypatch.setattr(tt_registry, "ENCODINGS", {})
    network_calls: list[tuple[Any, ...]] = []

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        network_calls.append((args, kwargs))
        raise AssertionError("Network download attempted during offline tiktoken load")

    monkeypatch.setattr(requests, "get", _forbid_network)
    try:
        decoder.decode([1, 2, 3], "text-embedding-3-large", allow_load=True)
        raise AssertionError("Expected UpstreamUnavailableError")
    except UpstreamUnavailableError as exc:
        assert exc.status_code == 503
        assert exc.code == "tokenizer_unavailable"
        assert "network downloads are disabled" in exc.message
    assert network_calls == [], f"Download guard failed to stop requests.get: {network_calls}"

    # 2b. warm_offline attempts all known tiktoken encodings (including p50k_base/r50k_base/gpt2/o200k_harmony)
    #     so any cached encoding supported by encoding_name_for_model is preloaded.
    attempted: list[str] = []
    orig_load = decoder._load_encoding_offline

    def _spy_load(name: str) -> Any:
        attempted.append(name)
        return orig_load(name)

    monkeypatch.setattr(decoder, "_load_encoding_offline", _spy_load)
    decoder.warm_offline()
    assert {"cl100k_base", "o200k_base", "p50k_base", "r50k_base", "gpt2"}.issubset(set(attempted))
    assert network_calls == []
    monkeypatch.setattr(decoder, "_load_encoding_offline", orig_load)

    # 3. With allow_load=False (request-time route behaviour) when not preloaded at warm-up -> 503 immediately.
    try:
        decoder.decode([1, 2, 3], "text-embedding-3-large", allow_load=False)
        raise AssertionError("Expected UpstreamUnavailableError")
    except UpstreamUnavailableError as exc:
        assert exc.status_code == 503
        assert exc.code == "tokenizer_unavailable"

    # 4. Missing tiktoken library raises 503 cleanly.
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    try:
        decoder.decode([1, 2, 3], "text-embedding-3-large", allow_load=True)
        raise AssertionError("Expected UpstreamUnavailableError")
    except UpstreamUnavailableError as exc:
        assert exc.status_code == 503
        assert exc.code == "tokenizer_unavailable"


def test_dimensions_shorten_renormalise_and_reject_zero_padding(tmp_path: Path) -> None:
    eng = FakeEmbeddingEngine(dimensions=64, supports_matryoshka=True, min_dimensions=8)
    app = build_app(tmp_path, engines={"embeddings": eng})

    with TestClient(app) as client:
        r_short = client.post("/v1/embeddings", json={"input": "test", "dimensions": 16})
        assert r_short.status_code == 200
        vec = r_short.json()["data"][0]["embedding"]
        assert len(vec) == 16
        norm = math.sqrt(sum(x * x for x in vec))
        assert abs(norm - 1.0) < 1e-5

        # Asking for more dimensions than native must error, never pad with zeros.
        r_pad = client.post("/v1/embeddings", json={"input": "test", "dimensions": 128})
        assert r_pad.status_code == 400
        assert r_pad.json()["error"]["code"] == "dimensions_exceed_native"

        # Below model minimum must error.
        r_small = client.post("/v1/embeddings", json={"input": "test", "dimensions": 4})
        assert r_small.status_code == 400
        assert r_small.json()["error"]["code"] == "dimensions_below_minimum"

    # Engine without Matryoshka support must reject shortening.
    fixed_eng = FakeEmbeddingEngine(dimensions=64, supports_matryoshka=False)
    app_fixed = build_app(tmp_path / "fixed", engines={"embeddings": fixed_eng})
    with TestClient(app_fixed) as client:
        r_refused = client.post("/v1/embeddings", json={"input": "test", "dimensions": 32})
        assert r_refused.status_code == 400
        assert r_refused.json()["error"]["code"] == "dimensions_shortening_unsupported"


def test_query_vs_document_honest_usage_validation_and_batch_limits(tmp_path: Path) -> None:
    # Default FakeEmbeddingEngine omits usage (never invents counts).
    eng_no_usage = FakeEmbeddingEngine(dimensions=16, token_counter=None)
    app1 = build_app(tmp_path / "u1", engines={"embeddings": eng_no_usage}, embed_max_batch_size=2)
    with TestClient(app1) as client:
        rq = client.post("/v1/embeddings", json={"input": "Klimaschutz", "input_type": "query"})
        rd = client.post("/v1/embeddings", json={"input": "Klimaschutz", "input_type": "document"})
        assert rq.status_code == 200 and rd.status_code == 200
        assert rq.json()["data"][0]["embedding"] != rd.json()["data"][0]["embedding"]
        assert "usage" not in rq.json()

        # Explicit null encoding_format uses default float.
        r_null_fmt = client.post("/v1/embeddings", json={"input": "ok", "encoding_format": None})
        assert r_null_fmt.status_code == 200
        assert isinstance(r_null_fmt.json()["data"][0]["embedding"], list)

        # Unknown fields, non-ASCII model, empty string, and empty token list return 400.
        assert client.post("/v1/embeddings", json={"input": "x", "user": "u1"}).status_code == 400
        assert client.post("/v1/embeddings", json={"input": "x", "model": "embed\u20131"}).status_code == 400
        assert client.post("/v1/embeddings", json={"input": ""}).status_code == 400
        assert client.post("/v1/embeddings", json={"input": [[]]}).status_code == 400

        r_bad_type = client.post("/v1/embeddings", json={"input": "x", "input_type": "other"})
        assert r_bad_type.status_code == 400

        r_batch = client.post("/v1/embeddings", json={"input": ["a", "b", "c"]})
        assert r_batch.status_code == 400
        assert r_batch.json()["error"]["code"] == "batch_limit_exceeded"

    # Engine with supports_input_type=False rejects input_type with 400.
    app_no_it = build_app(tmp_path / "no_it", engines={"embeddings": _NoInputTypeEmbeddingEngine(dimensions=16)})
    with TestClient(app_no_it) as client:
        r_no_it = client.post("/v1/embeddings", json={"input": "x", "input_type": "query"})
        assert r_no_it.status_code == 400
        assert r_no_it.json()["error"]["code"] == "input_type_unsupported"

    # When engine reports real token counts, usage is returned verbatim.
    eng_with_usage = FakeEmbeddingEngine(dimensions=16, token_counter=lambda s: len(s))
    app2 = build_app(tmp_path / "u2", engines={"embeddings": eng_with_usage})
    with TestClient(app2) as client:
        r = client.post("/v1/embeddings", json={"input": ["abc", "defgh"]})
        assert r.status_code == 200
        assert r.json()["usage"] == {"prompt_tokens": 8, "total_tokens": 8}


def test_embeddings_deadline_cancels_engine(tmp_path: Path) -> None:
    slow_eng = FakeEmbeddingEngine(dimensions=16, delay_s=2.0)
    app = build_app(tmp_path, engines={"embeddings": slow_eng}, embeddings_deadline_s=0.1)

    with TestClient(app) as client:
        r = client.post("/v1/embeddings", json={"input": "slow"})
        assert r.status_code == 504
        assert r.json()["error"]["code"] == "deadline_exceeded"
        assert slow_eng.cancelled_count == 1
