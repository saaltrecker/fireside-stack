"""Tests for POST /v1/pii/analyze and POST /v1/pii/anonymize (Presidio REST shape)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from gateway.engines.base import EngineHealth, PIIEngine, PIIEntity
from gateway.engines.fakes import FAKE_PII_ENTITIES, FakePIIEngine
from gateway.routes.pii import merge_chunk_entities
from tests.conftest import build_app


class _ScriptedPIIEngine(PIIEngine):
    """Returns caller-supplied PIIEntity detections verbatim to test merge and threshold logic."""

    def __init__(self, detections: list[PIIEntity]) -> None:
        self._detections = detections

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model="scripted-pii-1")

    def supported_entities(self) -> frozenset[str]:
        return FAKE_PII_ENTITIES

    async def analyze_chunk(
        self,
        text: str,
        *,
        language: str,
        entities: list[str] | None = None,
        timeout_s: float,
    ) -> list[PIIEntity]:
        allowed = set(entities) if entities is not None else FAKE_PII_ENTITIES
        return [e for e in self._detections if e.entity_type in allowed]


def test_exact_offsets_with_umlauts_and_emoji_codepoint_and_utf16(tmp_path: Path) -> None:
    # Worked text with German umlauts (BMP, 1 UTF-16 unit) and an emoji (U+1F600, 2 UTF-16 units).
    text = "Hallo Jürgen Müller 😀, ruf +49 30 123456 oder info@example.org an."
    assert text[6:19] == "Jürgen Müller"
    assert text[20] == "😀"
    assert text[27:40] == "+49 30 123456"
    assert text[46:62] == "info@example.org"

    app = build_app(tmp_path, engines={"pii": FakePIIEngine()})
    with TestClient(app) as client:
        # 1. Default Python code-point offsets.
        r_cp = client.post("/v1/pii/analyze", json={"text": text, "language": "de"})
        assert r_cp.status_code == 200
        cp_items = r_cp.json()
        assert cp_items == [
            {"entity_type": "PERSON", "start": 6, "end": 19, "score": 0.87},
            {"entity_type": "PHONE_NUMBER", "start": 27, "end": 40, "score": 0.95},
            {"entity_type": "EMAIL_ADDRESS", "start": 46, "end": 62, "score": 0.99},
        ]

        # 2. Exact UTF-16 code-unit offsets (shifted by +1 after the surrogate-pair emoji).
        r_u16 = client.post(
            "/v1/pii/analyze",
            json={"text": text, "language": "de", "offset_unit": "utf16"},
        )
        assert r_u16.status_code == 200
        u16_items = r_u16.json()
        assert u16_items == [
            {"entity_type": "PERSON", "start": 6, "end": 19, "score": 0.87},
            {"entity_type": "PHONE_NUMBER", "start": 28, "end": 41, "score": 0.95},
            {"entity_type": "EMAIL_ADDRESS", "start": 47, "end": 63, "score": 0.99},
        ]

        # 3. Anonymize with Presidio operators in both codepoint and utf16 modes.
        anonymizers = {
            "PERSON": {"type": "replace", "new_value": "[Name]"},
            "PHONE_NUMBER": {"type": "mask", "masking_char": "*", "chars_to_mask": 6, "from_end": True},
            "EMAIL_ADDRESS": {"type": "redact"},
        }
        a_cp = client.post(
            "/v1/pii/anonymize",
            json={"text": text, "analyzer_results": cp_items, "anonymizers": anonymizers},
        )
        assert a_cp.status_code == 200
        expected_text = "Hallo [Name] 😀, ruf +49 30 ****** oder  an."
        assert a_cp.json()["text"] == expected_text
        assert a_cp.json()["items"] == [
            {"start": 6, "end": 12, "entity_type": "PERSON", "text": "[Name]", "operator": "replace"},
            {"start": 20, "end": 33, "entity_type": "PHONE_NUMBER", "text": "+49 30 ******", "operator": "mask"},
            {"start": 39, "end": 39, "entity_type": "EMAIL_ADDRESS", "text": "", "operator": "redact"},
        ]

        a_u16 = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": u16_items,
                "anonymizers": anonymizers,
                "offset_unit": "utf16",
            },
        )
        assert a_u16.status_code == 200
        assert a_u16.json()["text"] == expected_text
        assert a_u16.json()["items"] == [
            {"start": 6, "end": 12, "entity_type": "PERSON", "text": "[Name]", "operator": "replace"},
            {"start": 21, "end": 34, "entity_type": "PHONE_NUMBER", "text": "+49 30 ******", "operator": "mask"},
            {"start": 40, "end": 40, "entity_type": "EMAIL_ADDRESS", "text": "", "operator": "redact"},
        ]

        # 4. UTF-16 offset splitting the surrogate pair at unit 21 must return 400.
        r_bad_u16 = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": [{"entity_type": "PERSON", "start": 20, "end": 21, "score": 0.9}],
                "offset_unit": "utf16",
            },
        )
        assert r_bad_u16.status_code == 400
        assert r_bad_u16.json()["code"] == "invalid_utf16_offset"


def test_long_text_overlap_chunking_preserves_boundary_entity(tmp_path: Path) -> None:
    # Place the phone number directly across the 60-character chunk boundary.
    text = ("word " * 10) + "xxx " + "+49 30 9876543" + " " + ("tail " * 10)
    assert text[54:68] == "+49 30 9876543"

    eng = FakePIIEngine()
    app = build_app(
        tmp_path,
        engines={"pii": eng},
        pii_chunk_chars=60,
        pii_chunk_overlap_chars=25,
    )
    with TestClient(app) as client:
        r = client.post("/v1/pii/analyze", json={"text": text, "language": "de"})
        assert r.status_code == 200
        assert eng.calls >= 2
        assert r.json() == [{"entity_type": "PHONE_NUMBER", "start": 54, "end": 68, "score": 0.95}]


def test_merge_prefers_complete_containing_span_at_chunk_boundary() -> None:
    partial = PIIEntity(entity_type="PHONE_NUMBER", start=54, end=60, score=0.96)
    complete = PIIEntity(entity_type="PHONE_NUMBER", start=54, end=68, score=0.91)
    merged = merge_chunk_entities([partial, complete])
    assert merged == [complete]


def test_overlapping_cross_type_spans_threshold_before_merge_and_empty_entities(tmp_path: Path) -> None:
    # 1. Cross-type overlapping spans (URL + EMAIL_ADDRESS) are both preserved in /analyze,
    #    and /anonymize covers every character of overlapping spans without leaking clear text.
    text = "Visit https://user@example.org/profile now."
    url_span = PIIEntity(entity_type="URL", start=6, end=38, score=0.96)
    email_span = PIIEntity(entity_type="EMAIL_ADDRESS", start=14, end=30, score=0.99)
    eng = _ScriptedPIIEngine([url_span, email_span])
    app = build_app(tmp_path / "overlap", engines={"pii": eng})

    with TestClient(app) as client:
        r_ana = client.post("/v1/pii/analyze", json={"text": text, "language": "en"})
        assert r_ana.status_code == 200
        items = r_ana.json()
        assert len(items) == 2
        assert {i["entity_type"] for i in items} == {"URL", "EMAIL_ADDRESS"}

        # Anonymize the overlapping spans: neither "https://" nor "user@example.org" may leak.
        r_anon = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": items,
                "anonymizers": {"DEFAULT": {"type": "replace", "new_value": "[REDACTED]"}},
            },
        )
        assert r_anon.status_code == 200
        assert r_anon.json()["text"] == "Visit [REDACTED] now."

        # Partial cross-type overlap also covers the full union with zero clear-text leak.
        r_partial = client.post(
            "/v1/pii/anonymize",
            json={
                "text": "Prefix SECRET_PART_ONE_TWO suffix",
                "analyzer_results": [
                    {"entity_type": "PERSON", "start": 7, "end": 18, "score": 0.90},
                    {"entity_type": "ORGANIZATION", "start": 14, "end": 26, "score": 0.95},
                ],
                "anonymizers": {"DEFAULT": {"type": "replace", "new_value": "[X]"}},
            },
        )
        assert r_partial.status_code == 200
        assert r_partial.json()["text"] == "Prefix [X] suffix"

    # 2. score_threshold is applied BEFORE merge so a below-threshold containing span
    #    does not discard an above-threshold inner span.
    eng_thr = _ScriptedPIIEngine(
        [
            PIIEntity(entity_type="PHONE_NUMBER", start=0, end=6, score=0.96),
            PIIEntity(entity_type="PHONE_NUMBER", start=0, end=14, score=0.91),
        ]
    )
    app_thr = build_app(tmp_path / "thr", engines={"pii": eng_thr})
    with TestClient(app_thr) as client:
        r_thr = client.post(
            "/v1/pii/analyze",
            json={"text": "+49 30 9876543", "language": "de", "score_threshold": 0.95},
        )
        assert r_thr.status_code == 200
        assert r_thr.json() == [{"entity_type": "PHONE_NUMBER", "start": 0, "end": 6, "score": 0.96}]


def test_category_filter_empty_entities_unknown_fields_and_raw_scores(tmp_path: Path) -> None:
    text = "Anna Schmidt (+49 30 123456) info@example.org"
    app = build_app(tmp_path, engines={"pii": FakePIIEngine()})

    with TestClient(app) as client:
        # Filter to PERSON only; raw score 0.87 is returned untouched (not rescaled).
        r_one = client.post(
            "/v1/pii/analyze",
            json={"text": text, "language": "de", "entities": ["PERSON"]},
        )
        assert r_one.status_code == 200
        assert r_one.json() == [{"entity_type": "PERSON", "start": 0, "end": 12, "score": 0.87}]

        # Empty entities list means all supported entities (Presidio convention).
        r_empty = client.post(
            "/v1/pii/analyze",
            json={"text": text, "language": "de", "entities": []},
        )
        assert r_empty.status_code == 200
        assert {e["entity_type"] for e in r_empty.json()} == {"PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"}

        # Score threshold filters against raw engine scores.
        r_thr = client.post(
            "/v1/pii/analyze",
            json={"text": text, "language": "de", "score_threshold": 0.96},
        )
        assert r_thr.status_code == 200
        assert [e["entity_type"] for e in r_thr.json()] == ["EMAIL_ADDRESS"]

        # Unknown category must return 400 rather than being silently dropped.
        r_unk = client.post(
            "/v1/pii/analyze",
            json={"text": text, "language": "de", "entities": ["PERSON", "BOGUS_CATEGORY"]},
        )
        assert r_unk.status_code == 400
        assert r_unk.json()["code"] == "unknown_entity_category"
        assert "BOGUS_CATEGORY" in r_unk.json()["error"]

        # Unknown top-level field returns 400.
        r_extra = client.post(
            "/v1/pii/analyze",
            json={"text": text, "language": "de", "correlation_id": "abc"},
        )
        assert r_extra.status_code == 400
        assert r_extra.json()["code"] == "unsupported_field"


def test_anonymize_hash_keep_and_unknown_operator(tmp_path: Path) -> None:
    text = "Mail info@example.org"
    app = build_app(tmp_path, engines={"pii": FakePIIEngine()})
    with TestClient(app) as client:
        # Unsalted sha256 hash.
        r_hash = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": [{"entity_type": "EMAIL_ADDRESS", "start": 5, "end": 21, "score": 0.99}],
                "anonymizers": {"EMAIL_ADDRESS": {"type": "hash", "hash_type": "sha256"}},
            },
        )
        assert r_hash.status_code == 200
        digest = hashlib.sha256(b"info@example.org").hexdigest()
        assert r_hash.json()["text"] == f"Mail {digest}"

        # Salted sha256 hash.
        r_salted = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": [{"entity_type": "EMAIL_ADDRESS", "start": 5, "end": 21, "score": 0.99}],
                "anonymizers": {"EMAIL_ADDRESS": {"type": "hash", "hash_type": "sha256", "salt": "pepper:"}},
            },
        )
        assert r_salted.status_code == 200
        salted_digest = hashlib.sha256(b"pepper:info@example.org").hexdigest()
        assert r_salted.json()["text"] == f"Mail {salted_digest}"

        # md5 is rejected (only sha256 and sha512 are permitted).
        r_md5 = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": [{"entity_type": "EMAIL_ADDRESS", "start": 5, "end": 21, "score": 0.99}],
                "anonymizers": {"EMAIL_ADDRESS": {"type": "hash", "hash_type": "md5"}},
            },
        )
        assert r_md5.status_code == 400

        # keep operator preserves the matched span verbatim.
        r_keep = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": [{"entity_type": "EMAIL_ADDRESS", "start": 5, "end": 21, "score": 0.99}],
                "anonymizers": {"EMAIL_ADDRESS": {"type": "keep"}},
            },
        )
        assert r_keep.status_code == 200
        assert r_keep.json()["text"] == text
        assert r_keep.json()["items"][0]["operator"] == "keep"

        # Unknown operator rejected with 400.
        r_bad_op = client.post(
            "/v1/pii/anonymize",
            json={
                "text": text,
                "analyzer_results": [{"entity_type": "EMAIL_ADDRESS", "start": 5, "end": 21, "score": 0.99}],
                "anonymizers": {"EMAIL_ADDRESS": {"type": "encrypt_unknown"}},
            },
        )
        assert r_bad_op.status_code == 400


def test_pii_deadline_and_503_before_warmup(tmp_path: Path) -> None:
    slow_eng = FakePIIEngine(delay_s=5.0)
    app_slow = build_app(tmp_path / "slow", engines={"pii": slow_eng}, pii_deadline_s=0.1)
    with TestClient(app_slow) as client:
        r = client.post("/v1/pii/analyze", json={"text": "Anna Schmidt", "language": "de"})
        assert r.status_code == 504
        assert r.json()["code"] == "deadline_exceeded"
        assert slow_eng.cancelled_count == 1

    app_cold = build_app(tmp_path / "cold", engines={"pii": FakePIIEngine()}, warm_on_startup=False, retry_after_s=3)
    with TestClient(app_cold) as client:
        r_cold = client.post("/v1/pii/analyze", json={"text": "Anna Schmidt", "language": "de"})
        assert r_cold.status_code == 503
        assert r_cold.headers["retry-after"] == "3"
