"""Personal data (PII) interface following Microsoft Presidio's open REST service.

Endpoints:
  POST /v1/pii/analyze     Detect entities; returns [{entity_type, start, end, score}, ...]
  POST /v1/pii/anonymize   Apply Presidio operators (replace, redact, mask, hash, keep)

Offsets are Python string indices (Unicode code points) by default. An optional
``offset_unit="utf16"`` converts offsets exactly to/from UTF-16 code units.
Long texts are chunked with configurable overlap and merged per entity type so
entities spanning a chunk boundary whose length does not exceed the overlap are
preserved. Engine scores are never rescaled or invented. Unknown categories in
``entities`` return HTTP 400 rather than being dropped; an empty ``entities`` list
means all supported categories (matching Presidio).
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
from collections import defaultdict
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from gateway.auth import require_auth
from gateway.config import Settings
from gateway.engines.base import PIIEngine, PIIEntity
from gateway.errors import DeadlineExceededError, GatewayError, InvalidRequestError, UpstreamResponseError
from gateway.logging import CallLogger
from gateway.runtime import (
    DEFAULT_MAX_JSON_BODY_BYTES,
    EngineRegistry,
    effective_deadline,
    mark_call_logged,
    read_json_body,
    run_with_deadline,
)

router = APIRouter(dependencies=[Depends(require_auth)])
_logger = logging.getLogger(__name__)

VALID_OFFSET_UNITS: frozenset[str] = frozenset({"codepoint", "utf16"})
VALID_OPERATORS: frozenset[str] = frozenset({"replace", "redact", "mask", "hash", "keep"})
VALID_HASH_TYPES: frozenset[str] = frozenset({"sha256", "sha512"})
SUPPORTED_ANALYZE_FIELDS: frozenset[str] = frozenset(
    {"text", "language", "offset_unit", "score_threshold", "entities"}
)
SUPPORTED_ANONYMIZE_FIELDS: frozenset[str] = frozenset(
    {"text", "analyzer_results", "anonymizers", "offset_unit"}
)
MAX_ANONYMIZE_ENTITIES = 10_000


def _validate_utf8(text: str, field_name: str = "text") -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidRequestError(
            f"Field '{field_name}' contains invalid Unicode surrogate characters.",
            code="invalid_unicode",
            style="flat",
        ) from exc


def codepoint_to_utf16(text: str, start: int, end: int) -> tuple[int, int]:
    """Convert a Python str [start, end) slice to exact UTF-16 code-unit offsets."""
    u16_start = len(text[:start].encode("utf-16-le")) // 2
    u16_len = len(text[start:end].encode("utf-16-le")) // 2
    return u16_start, u16_start + u16_len


def codepoint_to_utf16_table(text: str) -> list[int]:
    """Build an O(n) cumulative table mapping every Python str index to UTF-16 code units."""
    offsets = [0] * (len(text) + 1)
    u16_pos = 0
    for idx, ch in enumerate(text):
        u16_pos += 2 if ord(ch) > 0xFFFF else 1
        offsets[idx + 1] = u16_pos
    return offsets


def utf16_to_codepoint_map(text: str) -> dict[int, int]:
    """Build exact map from every valid UTF-16 code-unit boundary to Python str index."""
    mapping: dict[int, int] = {0: 0}
    u16_pos = 0
    for cp_idx, ch in enumerate(text):
        u16_pos += 2 if ord(ch) > 0xFFFF else 1
        mapping[u16_pos] = cp_idx + 1
    return mapping


def split_chunks_with_overlap(text: str, chunk_chars: int, overlap_chars: int) -> list[tuple[int, str]]:
    """Split ``text`` into overlapping ``(start_offset, slice)`` windows.

    Every window overlaps its predecessor by at least ``overlap_chars`` code points
    so an entity of length <= ``overlap_chars`` crossing the cut of chunk N lies
    intact inside chunk N+1.
    """
    n = len(text)
    if n <= chunk_chars:
        return [(0, text)]

    chunks: list[tuple[int, str]] = []
    pos = 0
    min_advance = max(1, chunk_chars - overlap_chars)

    while pos < n:
        end = min(pos + chunk_chars, n)
        if end < n:
            # Prefer a whitespace boundary near the end of the chunk without losing overlap progress.
            floor = pos + max(min_advance, int(chunk_chars * 0.8))
            cut = max(text.rfind("\n", floor, end), text.rfind(" ", floor, end))
            if cut > floor:
                end = cut + 1
        chunks.append((pos, text[pos:end]))
        if end >= n:
            break
        next_pos = max(pos + 1, end - overlap_chars)
        # Shift next_pos slightly left to whitespace if nearby, keeping full overlap coverage.
        ws_floor = max(pos + 1, next_pos - max(1, overlap_chars // 4))
        ws = text.rfind(" ", ws_floor, next_pos)
        if ws >= ws_floor:
            next_pos = ws + 1
        pos = next_pos

    return chunks


def merge_chunk_entities(entities: list[PIIEntity]) -> list[PIIEntity]:
    """Deduplicate and drop strictly contained overlapping spans per ``entity_type`` in O(n log n) time.

    Overlapping detections of DIFFERENT entity types (for example ``URL`` and
    ``EMAIL_ADDRESS``) are both preserved in ``/v1/pii/analyze`` output.
    Within the same ``entity_type``:
    - Exact duplicate spans keep the highest raw score.
    - A shorter span strictly contained in a surviving longer span (typical at a chunk cut) is
      superseded by the complete containing span.
    - Remaining partial overlaps (neither span containing the other) are both preserved so no
      detected span is dropped and raw engine scores remain unchanged.
    """
    if not entities:
        return []

    # 1. Exact span deduplication keeping the highest raw score.
    by_exact: dict[tuple[str, int, int], PIIEntity] = {}
    for ent in entities:
        key = (ent.entity_type, ent.start, ent.end)
        prev = by_exact.get(key)
        if prev is None or ent.score > prev.score:
            by_exact[key] = ent

    # 2. Group by entity_type and drop only strictly contained spans in O(n log n).
    by_type: dict[str, list[PIIEntity]] = defaultdict(list)
    for ent in by_exact.values():
        by_type[ent.entity_type].append(ent)

    chosen: list[PIIEntity] = []
    for group in by_type.values():
        group.sort(key=lambda e: (e.start, -e.end))
        max_end = -1
        for ent in group:
            if ent.end <= max_end:
                continue
            chosen.append(ent)
            max_end = ent.end

    chosen.sort(key=lambda e: (e.start, -e.end, e.entity_type))
    return chosen


def _operator_hiding_tier(op_cfg: dict[str, Any], span_len: int) -> int:
    """Rank an operator's hiding strength on a single span of length ``span_len``.

    2 = full-hiding (redact, replace, hash, or mask covering the whole span)
    1 = partial-hiding (mask with 0 < chars_to_mask < span_len)
    0 = non-hiding (keep, or mask with chars_to_mask == 0)
    """
    op_type = str(op_cfg.get("type", "replace")).strip().lower()
    if op_type in ("redact", "replace", "hash"):
        return 2
    if op_type == "keep":
        return 0
    raw_count = op_cfg.get("chars_to_mask")
    if raw_count is None or raw_count >= span_len:
        return 2
    if raw_count > 0:
        return 1
    return 0


def _resolve_anonymize_plans(
    entities: list[PIIEntity],
    anonymizers: dict[str, dict[str, Any]] | None = None,
) -> list[tuple[PIIEntity, dict[str, Any]]]:
    """Resolve overlapping spans into non-overlapping anonymization plans in O(n log n).

    Overlap rule (enforced so no span submitted with a hiding operator can leak clear text):
    - Overlapping spans (nested, partial, or chained) are grouped into one union span
      ``[min_start, max_end)``.
    - Each member's configured operator is ranked by hiding strength: full-hiding
      (``redact``, ``replace``, ``hash``, or a ``mask`` covering that span) > partial-hiding
      (``mask`` with ``chars_to_mask > 0``) > non-hiding (``keep``, or ``mask`` with
      ``chars_to_mask == 0``).
    - Within the highest strength tier present in the group, the highest-scoring span wins
      (ties broken by longer span, earlier start, then entity type).
    - When a multi-span overlap has a hiding ``mask`` winner (tier > 0), masking is applied to
      the full union span (preserving ``masking_char``) so neither ``from_end`` nor a smaller
      ``chars_to_mask`` can leave any part of a submitted hiding span in clear text.
    """
    if not entities:
        return []

    anon_map = anonymizers or {}
    default_op: dict[str, Any] = anon_map.get("DEFAULT") or {"type": "replace"}
    ordered = sorted(entities, key=lambda e: (e.start, -e.end, -e.score, e.entity_type))

    clusters: list[tuple[int, int, list[PIIEntity]]] = []
    for ent in ordered:
        if not clusters or ent.start >= clusters[-1][1]:
            clusters.append((ent.start, ent.end, [ent]))
        else:
            c_start, c_end, members = clusters[-1]
            members.append(ent)
            if ent.end > c_end:
                clusters[-1] = (c_start, ent.end, members)

    plans: list[tuple[PIIEntity, dict[str, Any]]] = []
    for c_start, c_end, members in clusters:
        best_key: tuple[int, float, int, int, str] | None = None
        winner_ent = members[0]
        winner_op = default_op
        winner_tier = 0
        for ent in members:
            op_cfg = anon_map.get(ent.entity_type) or default_op
            tier = _operator_hiding_tier(op_cfg, ent.end - ent.start)
            key = (-tier, -ent.score, -(ent.end - ent.start), ent.start, ent.entity_type)
            if best_key is None or key < best_key:
                best_key = key
                winner_ent = ent
                winner_op = op_cfg
                winner_tier = tier

        effective_op = winner_op
        if (
            len(members) > 1
            and winner_tier > 0
            and str(winner_op.get("type", "")).strip().lower() == "mask"
        ):
            effective_op = dict(winner_op)
            effective_op["chars_to_mask"] = None
            effective_op["from_end"] = False

        merged = PIIEntity(
            entity_type=winner_ent.entity_type,
            start=c_start,
            end=c_end,
            score=winner_ent.score,
        )
        plans.append((merged, effective_op))
    return plans


def resolve_anonymize_entities(
    entities: list[PIIEntity],
    anonymizers: dict[str, dict[str, Any]] | None = None,
) -> list[PIIEntity]:
    """Resolve overlapping spans for anonymization in O(n log n) while preserving full coverage."""
    return [ent for ent, _ in _resolve_anonymize_plans(entities, anonymizers)]


def _validate_operator_config(op_cfg: dict[str, Any], label: str) -> None:
    raw_type = op_cfg.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise InvalidRequestError(
            f"Operator config '{label}' must include a non-empty string 'type'.",
            style="flat",
        )
    op_type = raw_type.strip().lower()
    if op_type not in VALID_OPERATORS:
        raise InvalidRequestError(
            f"Unsupported anonymizer operator type {op_type!r}; expected one of: {', '.join(sorted(VALID_OPERATORS))}.",
            style="flat",
        )
    if op_type == "replace":
        if "new_value" in op_cfg and op_cfg["new_value"] is not None:
            if not isinstance(op_cfg["new_value"], str):
                raise InvalidRequestError(f"Operator '{label}' field 'new_value' must be a string.", style="flat")
            _validate_utf8(op_cfg["new_value"], f"anonymizers.{label}.new_value")
    elif op_type == "hash":
        raw_htype = op_cfg.get("hash_type")
        if raw_htype is not None:
            if not isinstance(raw_htype, str) or raw_htype.strip().lower() not in VALID_HASH_TYPES:
                raise InvalidRequestError(
                    f"Unsupported hash_type {raw_htype!r}; expected one of: sha256, sha512.",
                    style="flat",
                )
        if "salt" in op_cfg and op_cfg["salt"] is not None:
            if not isinstance(op_cfg["salt"], str):
                raise InvalidRequestError(f"Operator '{label}' field 'salt' must be a string.", style="flat")
            _validate_utf8(op_cfg["salt"], f"anonymizers.{label}.salt")
    elif op_type == "mask":
        if "masking_char" in op_cfg and op_cfg["masking_char"] is not None:
            mc = op_cfg["masking_char"]
            if not isinstance(mc, str) or len(mc) != 1:
                raise InvalidRequestError("Mask operator 'masking_char' must be a single character.", style="flat")
            _validate_utf8(mc, f"anonymizers.{label}.masking_char")
        if "from_end" in op_cfg and not isinstance(op_cfg["from_end"], bool):
            raise InvalidRequestError("Mask operator 'from_end' must be a boolean.", style="flat")
        if "chars_to_mask" in op_cfg and op_cfg["chars_to_mask"] is not None:
            raw_count = op_cfg["chars_to_mask"]
            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 0:
                raise InvalidRequestError(
                    "Mask operator 'chars_to_mask' must be a non-negative integer.",
                    style="flat",
                )


def _apply_operator(raw_span: str, entity_type: str, op_cfg: dict[str, Any]) -> tuple[str, str]:
    op_type = str(op_cfg["type"]).strip().lower()
    if op_type == "replace":
        new_val = op_cfg.get("new_value")
        replacement = f"<{entity_type}>" if new_val is None else str(new_val)
        return replacement, "replace"
    if op_type == "redact":
        return "", "redact"
    if op_type == "keep":
        return raw_span, "keep"
    if op_type == "hash":
        htype = str(op_cfg.get("hash_type") or "sha256").strip().lower()
        salt = op_cfg.get("salt") or ""
        digest = getattr(hashlib, htype)(f"{salt}{raw_span}".encode("utf-8")).hexdigest()
        return digest, "hash"

    # op_type == "mask"
    mask_char = op_cfg.get("masking_char") if op_cfg.get("masking_char") is not None else "*"
    from_end = bool(op_cfg.get("from_end", False))
    raw_count = op_cfg.get("chars_to_mask")
    chars_to_mask = len(raw_span) if raw_count is None else min(raw_count, len(raw_span))
    masked = mask_char * chars_to_mask
    if from_end:
        return raw_span[: len(raw_span) - chars_to_mask] + masked, "mask"
    return masked + raw_span[chars_to_mask:], "mask"


@router.post("/v1/pii/analyze")
async def analyze_pii(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: PIIEngine = registry.require_ready("pii", style="flat")
    deadline_s = effective_deadline(settings.pii_deadline_s, request, style="flat")

    max_body = max(DEFAULT_MAX_JSON_BODY_BYTES, settings.pii_max_chars * 4 + 65_536)
    body = await read_json_body(request, max_bytes=max_body, style="flat")
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.", style="flat")

    unknown_fields = sorted(set(body.keys()) - SUPPORTED_ANALYZE_FIELDS)
    if unknown_fields:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/pii/analyze: {', '.join(unknown_fields)}.",
            code="unsupported_field",
            style="flat",
        )

    text = body.get("text")
    if not isinstance(text, str):
        raise InvalidRequestError("Field 'text' must be a string.", style="flat")
    _validate_utf8(text, "text")
    if len(text) > settings.pii_max_chars:
        raise InvalidRequestError(
            f"Text length ({len(text)} chars) exceeds maximum allowed ({settings.pii_max_chars} chars).",
            code="text_too_long",
            style="flat",
        )

    language = body.get("language")
    if not isinstance(language, str) or not language.strip():
        raise InvalidRequestError("Field 'language' must be a non-empty string.", style="flat")
    language = language.strip()

    raw_unit = body.get("offset_unit")
    if raw_unit is None:
        offset_unit = "codepoint"
    elif isinstance(raw_unit, str):
        offset_unit = raw_unit.strip().lower()
    else:
        raise InvalidRequestError("Field 'offset_unit' must be 'codepoint' or 'utf16'.", style="flat")
    if offset_unit not in VALID_OFFSET_UNITS:
        raise InvalidRequestError(
            f"Unsupported offset_unit {offset_unit!r}; expected 'codepoint' or 'utf16'.",
            style="flat",
        )

    raw_threshold = body.get("score_threshold", 0.0)
    if raw_threshold is None:
        raw_threshold = 0.0
    if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
        raise InvalidRequestError("Field 'score_threshold' must be a number in [0.0, 1.0].", style="flat")
    try:
        score_threshold = float(raw_threshold)
    except OverflowError as exc:
        raise InvalidRequestError("Field 'score_threshold' must be between 0.0 and 1.0.", style="flat") from exc
    if not math.isfinite(score_threshold) or not (0.0 <= score_threshold <= 1.0):
        raise InvalidRequestError("Field 'score_threshold' must be between 0.0 and 1.0.", style="flat")

    requested_entities: list[str] | None = None
    if "entities" in body and body["entities"] is not None:
        raw_ents = body["entities"]
        if not isinstance(raw_ents, list) or not all(isinstance(x, str) and x.strip() for x in raw_ents):
            raise InvalidRequestError("Field 'entities' must be a list of non-empty category strings.", style="flat")
        if raw_ents:
            requested_entities = [x.strip() for x in raw_ents]
            supported = engine.supported_entities()
            unknown = sorted({cat for cat in requested_entities if cat not in supported})
            if unknown:
                raise InvalidRequestError(
                    f"Unknown PII category/categories: {', '.join(unknown)}. "
                    f"Supported categories: {', '.join(sorted(supported))}.",
                    code="unknown_entity_category",
                    style="flat",
                )
        # Empty list means all entities (matching Presidio's analyzer_engine).

    if not text:
        resp = JSONResponse([], status_code=200)
        call_logger.record(
            job="pii",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="ok",
            status_code=200,
            sizes={"input_chars": 0, "chunks": 0, "entities": 0},
        )
        mark_call_logged(request)
        return resp

    chunks = split_chunks_with_overlap(text, settings.pii_chunk_chars, settings.pii_chunk_overlap_chars)
    deadline_at = time.monotonic() + deadline_s

    async def _run_chunks_and_merge() -> tuple[list[dict[str, Any]], int]:
        collected: list[PIIEntity] = []
        dropped_invalid = 0
        for chunk_offset, chunk_text in chunks:
            rem = deadline_at - time.monotonic()
            if rem <= 0:
                raise DeadlineExceededError("pii", deadline_s, style="flat")
            found = await engine.analyze_chunk(
                chunk_text,
                language=language,
                entities=requested_entities,
                timeout_s=rem,
            )
            for ent in found:
                try:
                    raw_score = float(ent.score)
                except (TypeError, ValueError, OverflowError):
                    dropped_invalid += 1
                    continue
                if not math.isfinite(raw_score):
                    dropped_invalid += 1
                    continue
                if not (0 <= ent.start < ent.end <= len(chunk_text)):
                    dropped_invalid += 1
                    continue
                # Filter by score_threshold BEFORE merging so a lower-scoring containing span
                # cannot suppress a higher-scoring span that meets the threshold.
                if raw_score < score_threshold:
                    continue
                abs_start = chunk_offset + ent.start
                abs_end = chunk_offset + ent.end
                # Preserve engine score verbatim (never rescale or invent).
                collected.append(
                    PIIEntity(
                        entity_type=ent.entity_type,
                        start=abs_start,
                        end=abs_end,
                        score=raw_score,
                    )
                )
        merged = merge_chunk_entities(collected)
        u16_offsets = codepoint_to_utf16_table(text) if (offset_unit == "utf16" and merged) else None
        out_results: list[dict[str, Any]] = []
        for ent in merged:
            if u16_offsets is not None:
                s_out, e_out = u16_offsets[ent.start], u16_offsets[ent.end]
            else:
                s_out, e_out = ent.start, ent.end
            out_results.append(
                {
                    "entity_type": ent.entity_type,
                    "start": s_out,
                    "end": e_out,
                    "score": ent.score,
                }
            )
        return out_results, dropped_invalid

    try:
        results, dropped_invalid = await run_with_deadline(
            _run_chunks_and_merge(),
            deadline_s=deadline_s,
            job="pii",
            request=request,
            style="flat",
        )
    except GatewayError as exc:
        outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
        call_logger.record(
            job="pii",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"input_chars": len(text), "chunks": len(chunks)},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="pii",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={"input_chars": len(text), "chunks": len(chunks)},
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(
            f"PII engine failed ({type(exc).__name__}).",
            status_code=502,
            code="engine_error",
            style="flat",
        ) from exc

    sizes: dict[str, Any] = {"input_chars": len(text), "chunks": len(chunks), "entities": len(results)}
    if dropped_invalid > 0:
        _logger.warning("PII engine %s returned %d span(s) with invalid offsets or scores.", engine.engine_label, dropped_invalid)
        sizes["dropped_invalid_spans"] = dropped_invalid

    resp = JSONResponse(results, status_code=200)
    call_logger.record(
        job="pii",
        engine=engine.engine_label,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes=sizes,
    )
    mark_call_logged(request)
    return resp


@router.post("/v1/pii/anonymize")
async def anonymize_pii(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: PIIEngine = registry.require_ready("pii", style="flat")
    deadline_s = effective_deadline(settings.pii_deadline_s, request, style="flat")

    max_body = max(DEFAULT_MAX_JSON_BODY_BYTES, settings.pii_max_chars * 4 + 65_536)
    body = await read_json_body(request, max_bytes=max_body, style="flat")
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.", style="flat")

    unknown_fields = sorted(set(body.keys()) - SUPPORTED_ANONYMIZE_FIELDS)
    if unknown_fields:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/pii/anonymize: {', '.join(unknown_fields)}.",
            code="unsupported_field",
            style="flat",
        )

    text = body.get("text")
    if not isinstance(text, str):
        raise InvalidRequestError("Field 'text' must be a string.", style="flat")
    _validate_utf8(text, "text")
    if len(text) > settings.pii_max_chars:
        raise InvalidRequestError(
            f"Text length ({len(text)} chars) exceeds maximum allowed ({settings.pii_max_chars} chars).",
            code="text_too_long",
            style="flat",
        )

    raw_unit = body.get("offset_unit")
    if raw_unit is None:
        offset_unit = "codepoint"
    elif isinstance(raw_unit, str):
        offset_unit = raw_unit.strip().lower()
    else:
        raise InvalidRequestError("Field 'offset_unit' must be 'codepoint' or 'utf16'.", style="flat")
    if offset_unit not in VALID_OFFSET_UNITS:
        raise InvalidRequestError(
            f"Unsupported offset_unit {offset_unit!r}; expected 'codepoint' or 'utf16'.",
            style="flat",
        )

    raw_results = body.get("analyzer_results")
    if not isinstance(raw_results, list):
        raise InvalidRequestError("Field 'analyzer_results' must be a list of entity objects.", style="flat")
    if len(raw_results) > MAX_ANONYMIZE_ENTITIES:
        raise InvalidRequestError(
            f"analyzer_results contains {len(raw_results)} entries; maximum is {MAX_ANONYMIZE_ENTITIES}.",
            code="too_many_entities",
            style="flat",
        )

    anonymizers = body.get("anonymizers")
    if anonymizers is None:
        anonymizers = {}
    if not isinstance(anonymizers, dict):
        raise InvalidRequestError("Field 'anonymizers' must be an object mapping entity types to operators.", style="flat")
    # Validate every supplied operator config up front before processing entities.
    for k, v in anonymizers.items():
        if not isinstance(v, dict):
            raise InvalidRequestError(f"anonymizers[{k!r}] must be an operator configuration object.", style="flat")
        _validate_operator_config(v, str(k))

    u16_map = utf16_to_codepoint_map(text) if offset_unit == "utf16" else None

    parsed_entities: list[PIIEntity] = []
    for idx, item in enumerate(raw_results):
        if not isinstance(item, dict):
            raise InvalidRequestError(f"analyzer_results[{idx}] must be an object.", style="flat")
        etype = item.get("entity_type")
        start_raw = item.get("start")
        end_raw = item.get("end")
        score_raw = item.get("score")
        if not isinstance(etype, str) or not etype.strip():
            raise InvalidRequestError(f"analyzer_results[{idx}].entity_type must be a non-empty string.", style="flat")
        _validate_utf8(etype, f"analyzer_results[{idx}].entity_type")
        if (
            isinstance(start_raw, bool)
            or isinstance(end_raw, bool)
            or not isinstance(start_raw, int)
            or not isinstance(end_raw, int)
        ):
            raise InvalidRequestError(f"analyzer_results[{idx}] start and end must be integers.", style="flat")
        if score_raw is None:
            score_val = 0.0
        elif isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
            raise InvalidRequestError(f"analyzer_results[{idx}].score must be a finite number.", style="flat")
        else:
            try:
                score_val = float(score_raw)
            except OverflowError as exc:
                raise InvalidRequestError(f"analyzer_results[{idx}].score must be a finite number.", style="flat") from exc
            if not math.isfinite(score_val):
                raise InvalidRequestError(f"analyzer_results[{idx}].score must be a finite number.", style="flat")

        if u16_map is not None:
            if start_raw not in u16_map or end_raw not in u16_map:
                raise InvalidRequestError(
                    f"analyzer_results[{idx}] UTF-16 offsets [{start_raw}, {end_raw}) are out of bounds or split a surrogate pair.",
                    code="invalid_utf16_offset",
                    style="flat",
                )
            start_cp = u16_map[start_raw]
            end_cp = u16_map[end_raw]
        else:
            start_cp = start_raw
            end_cp = end_raw

        if not (0 <= start_cp < end_cp <= len(text)):
            raise InvalidRequestError(
                f"analyzer_results[{idx}] offsets [{start_raw}, {end_raw}) are out of range for text.",
                code="invalid_offset",
                style="flat",
            )
        parsed_entities.append(PIIEntity(entity_type=etype.strip(), start=start_cp, end=end_cp, score=score_val))

    max_output_chars = max(settings.pii_max_chars * 4, DEFAULT_MAX_JSON_BODY_BYTES)

    def _anonymize_sync() -> tuple[str, list[dict[str, Any]]]:
        plans = _resolve_anonymize_plans(parsed_entities, anonymizers)
        out_parts: list[str] = []
        out_items: list[dict[str, Any]] = []
        cursor = 0
        out_cursor = 0

        for ent, op_cfg in plans:
            prefix = text[cursor : ent.start]
            replacement, op_name = _apply_operator(text[ent.start : ent.end], ent.entity_type, op_cfg)
            if out_cursor + len(prefix) + len(replacement) > max_output_chars:
                raise InvalidRequestError(
                    f"Anonymized output exceeds maximum allowed size of {max_output_chars} characters.",
                    code="output_too_large",
                    style="flat",
                )
            out_parts.append(prefix)
            out_cursor += len(prefix)

            rep_start = out_cursor
            rep_end = out_cursor + len(replacement)
            out_parts.append(replacement)
            out_cursor = rep_end
            cursor = ent.end

            out_items.append(
                {
                    "start": rep_start,
                    "end": rep_end,
                    "entity_type": ent.entity_type,
                    "text": replacement,
                    "operator": op_name,
                }
            )

        suffix = text[cursor:]
        if out_cursor + len(suffix) > max_output_chars:
            raise InvalidRequestError(
                f"Anonymized output exceeds maximum allowed size of {max_output_chars} characters.",
                code="output_too_large",
                style="flat",
            )
        out_parts.append(suffix)
        anonymized_text = "".join(out_parts)

        if offset_unit == "utf16" and out_items:
            u16_offsets = codepoint_to_utf16_table(anonymized_text)
            for item in out_items:
                item["start"] = u16_offsets[item["start"]]
                item["end"] = u16_offsets[item["end"]]

        return anonymized_text, out_items

    try:
        anonymized_text, out_items = await run_with_deadline(
            asyncio.to_thread(_anonymize_sync),
            deadline_s=deadline_s,
            job="pii",
            request=request,
            style="flat",
        )
    except GatewayError as exc:
        outcome = (
            "timeout"
            if exc.status_code == 504
            else ("cancelled" if exc.status_code == 499 else ("rejected" if 400 <= exc.status_code < 500 else "error"))
        )
        call_logger.record(
            job="pii",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"input_chars": len(text)},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise

    resp = JSONResponse({"text": anonymized_text, "items": out_items}, status_code=200)
    call_logger.record(
        job="pii",
        engine=engine.engine_label,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"input_chars": len(text), "output_chars": len(anonymized_text), "entities": len(out_items)},
    )
    mark_call_logged(request)
    return resp
