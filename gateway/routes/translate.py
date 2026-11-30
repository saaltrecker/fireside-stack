"""Translation interface following LibreTranslate's open REST service.

Endpoints:
  POST /v1/translate   Translate text (string or list of strings) with source="auto" or explicit code
  POST /v1/detect      Detect language and confidence (in [0.0, 1.0])
  GET  /v1/languages   List supported source and target languages

Accepts both ``application/json`` and ``application/x-www-form-urlencoded`` bodies.

Guards enforced above the engine contract:
- Texts without alphabetic characters (for ``format="html"``, evaluated on tag-stripped
  visible text) are returned unchanged without calling the engine.
- Empty translations, outputs identical to a long translatable source in another
  language, and outputs disproportionately longer than the source (weighted by UTF-8
  byte length so logographic scripts such as Chinese expand cleanly) are reported as
  failed items (HTTP 502 with ``failed_items`` plus per-item ``translatedText`` holding
  successful translations and ``null`` for failed positions).
- Regional/script variants not explicitly supported by the engine return HTTP 400
  rather than being silently reduced to a base language code.
- Per-request deadlines, app-wide bounded parallelism across detection and translation,
  and client-disconnect cancellation propagation apply to every call.
"""
from __future__ import annotations

import asyncio
import re
import time
from html.parser import HTMLParser
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from gateway.auth import require_auth
from gateway.config import Settings
from gateway.engines.base import DetectedLanguage, TranslationEngine, TranslationRequest
from gateway.errors import (
    ClientDisconnectedError,
    DeadlineExceededError,
    GatewayError,
    InvalidRequestError,
    PayloadTooLargeError,
    UpstreamResponseError,
)
from gateway.logging import CallLogger
from gateway.runtime import (
    DEFAULT_MAX_JSON_BODY_BYTES,
    EngineRegistry,
    cancel_tasks_bounded,
    effective_deadline,
    mark_call_logged,
    read_json_body,
    run_with_deadline,
)

router = APIRouter(dependencies=[Depends(require_auth)])

VALID_FORMATS: frozenset[str] = frozenset({"text", "html"})
SUPPORTED_TRANSLATE_FIELDS: frozenset[str] = frozenset({"q", "source", "target", "format"})
SUPPORTED_DETECT_FIELDS: frozenset[str] = frozenset({"q"})

_HTML_TAG_FALLBACK_RE = re.compile(r"<[^>]*>")
_ACTIVE_HTML_TAG_RE = re.compile(r"<\s*(?:script|style)\b", re.IGNORECASE)
_TOKEN_EDGE_PUNCT = ".,;:!?()[]{}<>'\"\u00ab\u00bb\u201e\u201c\u201d\u2018\u2019\u2014\u2013-"


class _HTMLTextExtractor(HTMLParser):
    """Extract visible text nodes from HTML markup, ignoring tag names, attributes, and script/style."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self.has_script_or_style = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style"):
            self._skip_depth += 1
            self.has_script_or_style = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return " ".join(part.strip() for part in self._parts if part.strip())


def _extract_html_info(text: str) -> tuple[str, bool]:
    """Return ``(visible_text, has_script_or_style)`` extracted from HTML markup."""
    extractor = _HTMLTextExtractor()
    try:
        extractor.feed(text)
        extractor.close()
    except AssertionError:
        stripped = _HTML_TAG_FALLBACK_RE.sub(" ", text)
        return " ".join(stripped.split()), bool(_ACTIVE_HTML_TAG_RE.search(text))
    return extractor.get_text(), extractor.has_script_or_style


def strip_html_text(text: str) -> str:
    """Return visible text extracted from HTML markup."""
    visible, _ = _extract_html_info(text)
    return visible


def has_letters(text: str) -> bool:
    """Return True iff ``text`` contains at least one Unicode alphabetic character."""
    return any(ch.isalpha() for ch in text)


def _base_lang(code: str) -> str:
    """Return the lowercase primary language subtag for same-language heuristics."""
    cleaned = code.strip().lower().replace("_", "-")
    return cleaned.split("-", 1)[0]


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
        or 0x20000 <= cp <= 0x2CEAF
    )


def _is_url_or_email_or_path_token(raw_token: str) -> bool:
    """Classify URLs, email addresses, and slash-delimited paths in O(len(token)) time."""
    tok = raw_token.strip(".,;:!?()[]{}<>'\"«»„“”‘’")
    if not tok:
        return True
    low = tok.lower()
    if low.startswith(("http://", "https://", "www.")):
        return True
    if "/" in tok or "\\" in tok:
        return True
    at_idx = tok.find("@")
    if at_idx > 0 and "." in tok[at_idx + 1 :]:
        return True
    return False


def _has_enough_translatable_prose(text: str, min_chars: int) -> bool:
    """Return True only when ``text`` contains enough prose beyond URLs, emails, paths, codes, and name lists.

    Runs in linear O(n) time without backtracking regular expressions.
    """
    kept_tokens = [tok for tok in text.split() if not _is_url_or_email_or_path_token(tok)]
    cleaned = " ".join(kept_tokens)
    if len(cleaned) < min_chars:
        return False
    cjk_count = sum(1 for ch in cleaned if _is_cjk_char(ch))
    if cjk_count >= 8:
        return True

    total_words = 0
    uncased_words = 0
    lower_words = 0
    lower_content_words = 0

    for raw_tok in kept_tokens:
        tok = raw_tok.strip(_TOKEN_EDGE_PUNCT)
        if len(tok) < 2:
            continue
        if not all(ch.isalpha() or ch in ("'", "’", "-") for ch in tok):
            continue
        alpha_chars = [ch for ch in tok if ch.isalpha()]
        if len(alpha_chars) < 2:
            continue
        # Ignore all-uppercase codes and acronyms (for example "AB-CD-EF", "ISBN").
        if all(ch.isupper() for ch in alpha_chars):
            continue
        # Ignore hyphenated lowercase code lists whose every segment has at most 2 characters.
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            if parts and all(len(p) <= 2 for p in parts):
                continue

        total_words += 1
        has_cased = any(ch.islower() or ch.isupper() for ch in alpha_chars)
        if not has_cased:
            uncased_words += 1
        elif alpha_chars[0].islower():
            lower_words += 1
            if len(alpha_chars) >= 3:
                lower_content_words += 1

    if uncased_words >= 4:
        return True
    return total_words >= 4 and lower_words >= 2 and lower_content_words >= 1


def _validate_utf8(text: str, label: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidRequestError(
            f"{label} contains invalid Unicode surrogate characters.",
            code="invalid_unicode",
            style="flat",
        ) from exc


def _resolve_lang_code(code: str, supported_map: dict[str, str]) -> str | None:
    """Match a language code case-insensitively without silently stripping regional/script subtags."""
    cleaned = code.strip().lower()
    if not cleaned:
        return None
    return supported_map.get(cleaned)


async def _parse_json_or_form_body(
    request: Request,
    *,
    max_bytes: int,
    allow_repeated_q: bool = False,
) -> dict[str, Any]:
    ct = request.headers.get("content-type", "").lower()
    if "application/x-www-form-urlencoded" in ct:
        raw_cl = request.headers.get("content-length")
        if raw_cl is not None and raw_cl.strip():
            try:
                if int(raw_cl.strip()) > max_bytes:
                    raise PayloadTooLargeError(
                        f"Request body exceeds maximum size of {max_bytes} bytes.",
                        style="flat",
                    )
            except ValueError:
                pass
        raw_chunks: list[bytes] = []
        total = 0
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise PayloadTooLargeError(
                        f"Request body exceeds maximum size of {max_bytes} bytes.",
                        style="flat",
                    )
                raw_chunks.append(chunk)
        except ClientDisconnect as exc:
            raise ClientDisconnectedError("translation", style="flat") from exc
        from urllib.parse import parse_qsl

        try:
            decoded = b"".join(raw_chunks).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidRequestError("Form body must be valid UTF-8.", style="flat") from exc
        pairs = parse_qsl(decoded, keep_blank_values=True)
        out: dict[str, Any] = {}
        q_vals: list[str] = []
        for k, v in pairs:
            if k == "q":
                q_vals.append(v)
            else:
                out[k] = v
        if q_vals:
            if allow_repeated_q and len(q_vals) > 1:
                out["q"] = q_vals
            else:
                out["q"] = q_vals[-1]
        return out

    body = await read_json_body(request, max_bytes=max_bytes, style="flat")
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.", style="flat")
    return body


def verify_translation_output(
    *,
    source_text: str,
    translated_text: str,
    source_lang: str | None,
    source_confidence: float,
    target_lang: str,
    settings: Settings,
    fmt: Literal["text", "html"] = "text",
) -> tuple[str, str] | None:
    """Verify engine output against injection and degeneration failure modes.

    Returns ``(failure_code, message)`` on failure or ``None`` if acceptable.
    """
    src_raw = source_text.strip()
    out_raw = translated_text.strip()

    if not out_raw:
        return ("empty_translation", "Translation engine returned an empty result.")

    if fmt == "html":
        src_visible, src_has_active = _extract_html_info(src_raw)
        out_visible, out_has_active = _extract_html_info(out_raw)
        if out_has_active and not src_has_active:
            return ("unsafe_html_output", "Translation engine returned unexpected script or style markup.")
    else:
        src_visible = src_raw
        out_visible = out_raw

    if fmt == "html" and has_letters(src_visible) and not out_visible:
        return ("empty_translation", "Translation engine returned markup with no visible text.")

    # Check cheap conditions before scanning source prose.
    if (
        source_lang is not None
        and source_lang != "und"
        and _base_lang(source_lang) != _base_lang(target_lang)
        and source_confidence >= 0.7
        and out_visible.casefold() == src_visible.casefold()
        and _has_enough_translatable_prose(src_visible, settings.translate_unchanged_min_chars)
    ):
        return (
            "unchanged_translation",
            f"Translation output is identical to long source text in '{source_lang}' (target '{target_lang}').",
        )

    # Weight effective source length by UTF-8 byte length so CJK/logographic scripts
    # (3 bytes per character) are not falsely rejected when expanding into Latin scripts.
    effective_src_len = max(len(src_visible), len(src_visible.encode("utf-8")))
    max_len = max(
        int(settings.translate_max_expansion_ratio * effective_src_len),
        settings.translate_max_expansion_floor_chars,
    )
    if len(out_visible) > max_len:
        return (
            "excessive_length",
            f"Translation output ({len(out_visible)} chars) exceeds maximum allowed length ({max_len} chars) for source.",
        )

    if fmt == "html":
        effective_raw_src_len = max(len(src_raw), len(src_raw.encode("utf-8")))
        max_raw_len = max(
            int(settings.translate_max_expansion_ratio * effective_raw_src_len),
            settings.translate_max_expansion_floor_chars,
        )
        if len(out_raw) > max_raw_len:
            return (
                "excessive_length",
                f"Translation HTML output ({len(out_raw)} chars) exceeds maximum allowed length ({max_raw_len} chars) for source.",
            )

    return None


@router.get("/v1/languages")
async def list_languages(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: TranslationEngine = registry.require_ready("translation", style="flat")
    langs = engine.supported_languages()
    resp = JSONResponse(
        [{"code": lang.code, "name": lang.name, "targets": list(lang.targets)} for lang in langs],
        status_code=200,
    )
    call_logger.record(
        job="translation",
        engine=engine.engine_label,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"languages": len(langs)},
    )
    mark_call_logged(request)
    return resp


@router.post("/v1/detect")
async def detect_language(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    sem: asyncio.Semaphore = request.app.state.translate_semaphore
    t0 = time.monotonic()

    engine: TranslationEngine = registry.require_ready("translation", style="flat")
    deadline_s = effective_deadline(settings.translation_deadline_s, request, style="flat")

    max_body = max(DEFAULT_MAX_JSON_BODY_BYTES, settings.translate_max_item_chars * 4 + 65_536)
    body = await _parse_json_or_form_body(request, max_bytes=max_body, allow_repeated_q=False)

    unknown_fields = sorted(set(body.keys()) - SUPPORTED_DETECT_FIELDS)
    if unknown_fields:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/detect: {', '.join(unknown_fields)}.",
            code="unsupported_field",
            style="flat",
        )

    q = body.get("q")
    if not isinstance(q, str):
        raise InvalidRequestError("Field 'q' must be a string.", style="flat")
    _validate_utf8(q, "Field 'q'")
    if len(q) > settings.translate_max_item_chars:
        raise InvalidRequestError(
            f"Text length ({len(q)} chars) exceeds max_item_chars ({settings.translate_max_item_chars}).",
            code="item_too_long",
            style="flat",
        )

    if not has_letters(q):
        resp = JSONResponse([{"language": "und", "confidence": 0.0}], status_code=200)
        call_logger.record(
            job="translation",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="ok",
            status_code=200,
            sizes={"input_chars": len(q), "engine_calls": 0},
        )
        mark_call_logged(request)
        return resp

    deadline_at = time.monotonic() + deadline_s

    async def _detect_guarded() -> list[DetectedLanguage]:
        async with sem:
            rem = deadline_at - time.monotonic()
            if rem <= 0:
                raise DeadlineExceededError("translation", deadline_s, style="flat")
            return await engine.detect_language(q, timeout_s=rem)

    try:
        detected = await run_with_deadline(
            _detect_guarded(),
            deadline_s=deadline_s,
            job="translation",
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
            job="translation",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"input_chars": len(q)},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="translation",
            engine=engine.engine_label,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={"input_chars": len(q)},
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(
            f"Language detection engine failed ({type(exc).__name__}).",
            status_code=502,
            code="engine_error",
            style="flat",
        ) from exc

    out = [
        {"language": d.language, "confidence": round(max(0.0, min(1.0, float(d.confidence))), 4)}
        for d in sorted(detected, key=lambda item: -item.confidence)
    ]
    resp = JSONResponse(out, status_code=200)
    call_logger.record(
        job="translation",
        engine=engine.engine_label,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"input_chars": len(q), "engine_calls": 1},
    )
    mark_call_logged(request)
    return resp


@router.post("/v1/translate")
async def translate_text(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    sem: asyncio.Semaphore = request.app.state.translate_semaphore
    t0 = time.monotonic()

    engine: TranslationEngine = registry.require_ready("translation", style="flat")
    deadline_s = effective_deadline(settings.translation_deadline_s, request, style="flat")

    max_body = max(DEFAULT_MAX_JSON_BODY_BYTES, settings.translate_max_total_chars * 4 + 65_536)
    body = await _parse_json_or_form_body(request, max_bytes=max_body, allow_repeated_q=True)

    unknown_fields = sorted(set(body.keys()) - SUPPORTED_TRANSLATE_FIELDS)
    if unknown_fields:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/translate: {', '.join(unknown_fields)}.",
            code="unsupported_field",
            style="flat",
        )

    raw_q = body.get("q")
    if isinstance(raw_q, str):
        is_batch = False
        texts = [raw_q]
    elif isinstance(raw_q, list) and raw_q and all(isinstance(x, str) for x in raw_q):
        is_batch = True
        texts = list(raw_q)
    else:
        raise InvalidRequestError("Field 'q' must be a string or non-empty list of strings.", style="flat")

    if len(texts) > settings.translate_max_batch_size:
        raise InvalidRequestError(
            f"Batch size ({len(texts)}) exceeds max_batch_size ({settings.translate_max_batch_size}).",
            code="batch_limit_exceeded",
            style="flat",
        )
    total_chars = 0
    for idx, txt in enumerate(texts):
        _validate_utf8(txt, f"q[{idx}]")
        if len(txt) > settings.translate_max_item_chars:
            raise InvalidRequestError(
                f"q[{idx}] length ({len(txt)} chars) exceeds max_item_chars ({settings.translate_max_item_chars}).",
                code="item_too_long",
                style="flat",
            )
        total_chars += len(txt)
    if total_chars > settings.translate_max_total_chars:
        raise InvalidRequestError(
            f"Total batch characters ({total_chars}) exceeds max_total_chars ({settings.translate_max_total_chars}).",
            code="batch_too_long",
            style="flat",
        )

    raw_fmt = body.get("format")
    if raw_fmt is None:
        fmt_raw = "text"
    elif isinstance(raw_fmt, str):
        fmt_raw = raw_fmt.strip().lower()
    else:
        raise InvalidRequestError("Field 'format' must be 'text' or 'html'.", style="flat")
    if fmt_raw not in VALID_FORMATS:
        raise InvalidRequestError(
            f"Unsupported format {fmt_raw!r}; expected 'text' or 'html'.",
            style="flat",
        )
    fmt: Literal["text", "html"] = fmt_raw  # type: ignore[assignment]

    langs = engine.supported_languages()
    supported_map: dict[str, str] = {lang.code.lower(): lang.code for lang in langs}
    targets_by_source: dict[str, set[str]] = {
        lang.code: {t.lower() for t in lang.targets} for lang in langs
    }
    supported_display = ", ".join(sorted(supported_map.values()))

    raw_target = body.get("target")
    if not isinstance(raw_target, str) or not raw_target.strip():
        raise InvalidRequestError("Field 'target' is required.", style="flat")
    target_lang = _resolve_lang_code(raw_target, supported_map)
    if target_lang is None:
        raise InvalidRequestError(
            f"Unsupported target language {raw_target!r}. Supported: {supported_display}.",
            code="unsupported_language",
            style="flat",
        )

    raw_source = body.get("source", "auto")
    if raw_source is None:
        raw_source = "auto"
    if not isinstance(raw_source, str) or not raw_source.strip():
        raise InvalidRequestError("Field 'source' must be 'auto' or a language code.", style="flat")
    is_auto = raw_source.strip().lower() == "auto"
    explicit_source: str | None = None
    if not is_auto:
        explicit_source = _resolve_lang_code(raw_source, supported_map)
        if explicit_source is None:
            raise InvalidRequestError(
                f"Unsupported source language {raw_source!r}. Supported: auto, {supported_display}.",
                code="unsupported_language",
                style="flat",
            )
        allowed_targets = targets_by_source.get(explicit_source)
        if (
            explicit_source.lower() != target_lang.lower()
            and allowed_targets
            and target_lang.lower() not in allowed_targets
        ):
            raise InvalidRequestError(
                f"Translation pair '{explicit_source}' -> '{target_lang}' is not supported by this engine.",
                code="unsupported_language_pair",
                style="flat",
            )

    deadline_at = time.monotonic() + deadline_s
    engine_calls = 0
    model_used = ""

    async def _detect_one(sample_text: str) -> DetectedLanguage:
        async with sem:
            rem = deadline_at - time.monotonic()
            if rem <= 0:
                raise DeadlineExceededError("translation", deadline_s, style="flat")
            candidates = await engine.detect_language(sample_text, timeout_s=rem)
        if candidates:
            best = max(candidates, key=lambda c: c.confidence)
            return DetectedLanguage(
                language=best.language,
                confidence=round(max(0.0, min(1.0, float(best.confidence))), 4),
            )
        return DetectedLanguage(language="und", confidence=0.0)

    async def _process_item(index: int, text: str) -> tuple[str | None, dict[str, Any] | None, dict[str, Any] | None]:
        nonlocal engine_calls, model_used

        visible_src = strip_html_text(text) if fmt == "html" else text
        # Texts without visible letters bypass both detection and translation engines.
        if not has_letters(visible_src):
            det_info = {"language": "und", "confidence": 0.0} if is_auto else None
            return text, det_info, None

        detected_lang: DetectedLanguage | None = None
        src_lang = explicit_source
        src_conf = 1.0

        if is_auto:
            detected_lang = await _detect_one(visible_src)
            src_lang = _resolve_lang_code(detected_lang.language, supported_map) or detected_lang.language
            src_conf = detected_lang.confidence

        det_dict = (
            {"language": detected_lang.language, "confidence": detected_lang.confidence}
            if detected_lang is not None
            else None
        )

        # Same-language passthrough for explicit source == target, or confident auto-detect on >= 20 visible chars.
        if not is_auto and src_lang is not None and src_lang.lower() == target_lang.lower():
            return text, det_dict, None
        same_base_auto = is_auto and src_lang is not None and _base_lang(src_lang) == _base_lang(target_lang)
        if same_base_auto and src_conf >= 0.9 and len(visible_src.strip()) >= 20:
            return text, det_dict, None

        # Enforce advertised LanguageInfo.targets for confident auto-detected languages as well.
        if (
            is_auto
            and src_lang is not None
            and src_lang.lower() in supported_map
            and src_conf >= 0.8
            and not same_base_auto
        ):
            allowed_targets = targets_by_source.get(src_lang)
            if allowed_targets and target_lang.lower() not in allowed_targets:
                raise InvalidRequestError(
                    f"Translation pair '{src_lang}' -> '{target_lang}' is not supported by this engine.",
                    code="unsupported_language_pair",
                    style="flat",
                )

        resolved_for_engine = (
            src_lang
            if (
                not is_auto
                or (
                    src_lang is not None
                    and src_lang.lower() in supported_map
                    and src_conf >= 0.8
                    and not same_base_auto
                )
            )
            else None
        )
        req = TranslationRequest(
            text=text,
            source_language=resolved_for_engine,
            target_language=target_lang,
            format=fmt,
        )
        async with sem:
            rem = deadline_at - time.monotonic()
            if rem <= 0:
                raise DeadlineExceededError("translation", deadline_s, style="flat")
            engine_calls += 1
            out = await engine.translate(req, timeout_s=rem)
            if out.model:
                model_used = out.model

        verify_src_lang = src_lang
        verify_src_conf = src_conf
        failure = verify_translation_output(
            source_text=text,
            translated_text=out.text,
            source_lang=verify_src_lang,
            source_confidence=verify_src_conf,
            target_lang=target_lang,
            settings=settings,
            fmt=fmt,
        )
        # If an explicit-source request produced an unchanged output, check whether the
        # input was already written in the target language before flagging it as copied.
        if failure is not None and failure[0] == "unchanged_translation" and not is_auto:
            try:
                check_det = await _detect_one(visible_src)
            except (DeadlineExceededError, asyncio.CancelledError):
                raise
            except Exception:
                check_det = None
            if check_det is not None:
                det_code = _resolve_lang_code(check_det.language, supported_map) or check_det.language
                if _base_lang(det_code) == _base_lang(target_lang) and check_det.confidence >= 0.7:
                    failure = None

        if failure is not None:
            fail_code, fail_msg = failure
            return None, det_dict, {"index": index, "code": fail_code, "message": fail_msg}

        return out.text, det_dict, None

    async def _run_all() -> list[tuple[str | None, dict[str, Any] | None, dict[str, Any] | None]]:
        tasks = [asyncio.create_task(_process_item(i, txt)) for i, txt in enumerate(texts)]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            await cancel_tasks_bounded(tasks, timeout_s=0.5)
            raise

    try:
        item_results = await run_with_deadline(
            _run_all(),
            deadline_s=deadline_s,
            job="translation",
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
            job="translation",
            engine=engine.engine_label,
            model=model_used or None,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"items": len(texts), "input_chars": total_chars, "engine_calls": engine_calls},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="translation",
            engine=engine.engine_label,
            model=model_used or None,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={"items": len(texts), "input_chars": total_chars, "engine_calls": engine_calls},
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(
            f"Translation engine failed ({type(exc).__name__}).",
            status_code=502,
            code="engine_error",
            style="flat",
        ) from exc

    translated_list = [t for t, _, _ in item_results]
    detected_list = [d for _, d, _ in item_results]
    failed_items = [fail for _, _, fail in item_results if fail is not None]

    if failed_items:
        primary_code = failed_items[0]["code"] if len(failed_items) == 1 else "translation_verification_failed"
        primary_msg = (
            failed_items[0]["message"]
            if len(failed_items) == 1
            else f"{len(failed_items)} of {len(texts)} item(s) failed translation verification."
        )
        extra_payload: dict[str, Any] = {
            "failed_items": failed_items,
            "translatedText": translated_list if is_batch else translated_list[0],
        }
        if is_auto:
            extra_payload["detectedLanguage"] = detected_list if is_batch else detected_list[0]
        call_logger.record(
            job="translation",
            engine=engine.engine_label,
            model=model_used or None,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={
                "items": len(texts),
                "input_chars": total_chars,
                "engine_calls": engine_calls,
                "failed_items": len(failed_items),
            },
            error_code=primary_code,
        )
        mark_call_logged(request)
        raise UpstreamResponseError(
            primary_msg,
            status_code=502,
            code=primary_code,
            style="flat",
            extra=extra_payload,
        )

    if is_batch:
        resp_body: dict[str, Any] = {"translatedText": translated_list}
        if is_auto:
            resp_body["detectedLanguage"] = detected_list
    else:
        resp_body = {"translatedText": translated_list[0]}
        if is_auto:
            resp_body["detectedLanguage"] = detected_list[0]

    resp = JSONResponse(resp_body, status_code=200)
    call_logger.record(
        job="translation",
        engine=engine.engine_label,
        model=model_used or None,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={"items": len(texts), "input_chars": total_chars, "engine_calls": engine_calls},
    )
    mark_call_logged(request)
    return resp
