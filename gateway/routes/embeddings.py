"""Embeddings interface: POST /v1/embeddings and GET /v1/embeddings/info.

Supports OpenAI-shaped inputs (string, list of strings, list of token IDs, or list
of token-ID lists), optional Matryoshka dimension shortening with L2 re-normalisation
(never zero-padding), float and base64 float32 encoding, honest optional token counts,
batch limits, and an optional ``input_type`` extension (``"query"`` or ``"document"``).

Token-ID encodings are loaded offline during warm-up (never downloaded or parsed on
the event loop inside a request). Decoding runs in a worker thread inside the request
deadline.
"""
from __future__ import annotations

import asyncio
import base64
import math
import os
import struct
import threading
import time
from collections.abc import Iterable
from typing import Any, Literal, Protocol

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from gateway.auth import require_auth
from gateway.config import Settings
from gateway.engines.base import EmbeddingEngine, EmbeddingInfo
from gateway.errors import (
    DeadlineExceededError,
    GatewayError,
    InvalidRequestError,
    UpstreamResponseError,
    UpstreamUnavailableError,
)
from gateway.logging import CallLogger
from gateway.runtime import (
    DEFAULT_MAX_JSON_BODY_BYTES,
    EngineRegistry,
    effective_deadline,
    mark_call_logged,
    read_json_body,
    run_with_deadline,
    validate_model_name,
)

router = APIRouter(dependencies=[Depends(require_auth)])

SUPPORTED_EMBEDDING_FIELDS: frozenset[str] = frozenset(
    {"model", "input", "encoding_format", "dimensions", "input_type"}
)

# Known OpenAI model-to-tiktoken encoding names so resolution does not depend on network metadata.
MODEL_TO_ENCODING: dict[str, str] = {
    "text-embedding-3-large": "cl100k_base",
    "text-embedding-3-small": "cl100k_base",
    "text-embedding-ada-002": "cl100k_base",
    "gpt-4": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
    "gpt-4o": "o200k_base",
    "gpt-4o-mini": "o200k_base",
}

DEFAULT_PRELOAD_ENCODINGS: tuple[str, ...] = (
    "cl100k_base",
    "o200k_base",
    "p50k_base",
    "p50k_edit",
    "r50k_base",
    "gpt2",
    "o200k_harmony",
)

# Process-wide lock around mutating tiktoken.load.read_file and os.environ['TIKTOKEN_CACHE_DIR'].
_TIKTOKEN_LOAD_LOCK = threading.Lock()


class TokenDecoder(Protocol):
    """Decodes integer token-id lists according to the requested model name."""

    def decode(self, token_ids: list[int], model_name: str) -> str:
        ...


class TiktokenDecoder:
    """Offline-safe tiktoken decoder that loads cached BPE files at warm-up and blocks network downloads."""

    def __init__(self, cache_dir: str = "") -> None:
        self._cache_dir = cache_dir.strip()
        self._lock = threading.Lock()
        self._encodings: dict[str, Any] = {}
        self._warmed: bool = False

    def loaded_encodings(self) -> list[str]:
        with self._lock:
            return sorted(self._encodings.keys())

    def encoding_name_for_model(self, model_name: str) -> str | None:
        name = model_name.strip()
        if not name:
            return None
        if name in MODEL_TO_ENCODING:
            return MODEL_TO_ENCODING[name]
        try:
            import tiktoken.model as tt_model  # type: ignore[import-untyped]
        except ImportError:
            return None
        if name in getattr(tt_model, "MODEL_TO_ENCODING", {}):
            return tt_model.MODEL_TO_ENCODING[name]
        for prefix, enc_name in getattr(tt_model, "MODEL_PREFIX_TO_ENCODING", {}).items():
            if name.startswith(prefix):
                return enc_name
        return None

    def _load_encoding_offline(self, encoding_name: str) -> Any:
        with self._lock:
            existing = self._encodings.get(encoding_name)
            if existing is not None:
                return existing

        with _TIKTOKEN_LOAD_LOCK:
            with self._lock:
                existing = self._encodings.get(encoding_name)
                if existing is not None:
                    return existing
            try:
                import tiktoken  # type: ignore[import-untyped]
                import tiktoken.load as tt_load  # type: ignore[import-untyped]
            except ImportError as exc:
                raise UpstreamUnavailableError(
                    "Token-id input requires the 'tiktoken' package, which is not installed.",
                    code="tokenizer_unavailable",
                ) from exc

            # Fail closed if tiktoken.load.read_file cannot be intercepted.
            orig_read_file = getattr(tt_load, "read_file", None)
            if not callable(orig_read_file):
                raise UpstreamUnavailableError(
                    f"Unable to enforce offline loading for tiktoken encoding '{encoding_name}'.",
                    code="tokenizer_unavailable",
                )

            prev_cache_env = os.environ.get("TIKTOKEN_CACHE_DIR")
            if self._cache_dir:
                os.environ["TIKTOKEN_CACHE_DIR"] = self._cache_dir

            def _offline_only_read_file(blobpath: str) -> bytes:
                if blobpath.startswith(("http://", "https://")):
                    raise UpstreamUnavailableError(
                        f"tiktoken encoding '{encoding_name}' is not present in the local cache "
                        "(network downloads are disabled).",
                        code="tokenizer_unavailable",
                    )
                return orig_read_file(blobpath)

            try:
                tt_load.read_file = _offline_only_read_file
                enc = tiktoken.get_encoding(encoding_name)
            except GatewayError:
                raise
            except Exception as exc:
                raise UpstreamUnavailableError(
                    f"tiktoken encoding '{encoding_name}' is unavailable offline: {type(exc).__name__}.",
                    code="tokenizer_unavailable",
                ) from exc
            finally:
                tt_load.read_file = orig_read_file
                if self._cache_dir:
                    if prev_cache_env is None:
                        os.environ.pop("TIKTOKEN_CACHE_DIR", None)
                    else:
                        os.environ["TIKTOKEN_CACHE_DIR"] = prev_cache_env

        with self._lock:
            self._encodings[encoding_name] = enc
        return enc

    def warm_offline(self, encoding_names: Iterable[str] | None = None) -> list[str]:
        """Preload locally cached encodings during warm-up without making network calls."""
        if encoding_names is None:
            try:
                import tiktoken  # type: ignore[import-untyped]

                names_fn = getattr(tiktoken, "list_encoding_names", None)
                names: Iterable[str] = list(names_fn()) if callable(names_fn) else DEFAULT_PRELOAD_ENCODINGS
            except ImportError:
                names = DEFAULT_PRELOAD_ENCODINGS
        else:
            names = encoding_names
        for enc_name in names:
            try:
                self._load_encoding_offline(enc_name)
            except GatewayError:
                continue
        with self._lock:
            self._warmed = True
            return sorted(self._encodings.keys())

    def decode(self, token_ids: list[int], model_name: str, *, allow_load: bool = True) -> str:
        encoding_name = self.encoding_name_for_model(model_name)
        if encoding_name is None:
            raise InvalidRequestError(
                f"No tiktoken encoding is known for model {model_name!r}; "
                "specify the embedding model name (for example 'text-embedding-3-large') when sending token IDs.",
                code="unknown_tokenizer_model",
            )
        with self._lock:
            enc = self._encodings.get(encoding_name)
        if enc is None:
            if not allow_load:
                raise UpstreamUnavailableError(
                    f"tiktoken encoding '{encoding_name}' was not loaded during warm-up "
                    "(pre-cache the encoding file in FS_TIKTOKEN_CACHE_DIR and call POST /admin/warm).",
                    code="tokenizer_unavailable",
                )
            enc = self._load_encoding_offline(encoding_name)

        n_vocab = getattr(enc, "n_vocab", None)
        if isinstance(n_vocab, int):
            for tok in token_ids:
                if tok < 0 or tok >= n_vocab:
                    raise InvalidRequestError(
                        f"Token ID {tok} is out of range for encoding '{encoding_name}' (vocab size {n_vocab}).",
                        code="invalid_token_ids",
                    )
        try:
            return str(enc.decode(token_ids))
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise InvalidRequestError(
                f"Invalid token IDs for encoding '{encoding_name}': {exc}",
                code="invalid_token_ids",
            ) from exc


def _is_int_strict(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_utf8(text: str, label: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidRequestError(
            f"{label} contains invalid Unicode surrogate characters.",
            code="invalid_unicode",
        ) from exc


def _classify_and_validate_input(
    raw_input: Any,
    *,
    max_batch_size: int,
) -> tuple[str, Any]:
    """Validate input shape synchronously before decoding/embedding.

    Returns ``("texts", list[str])`` or ``("token_batches", list[list[int]])``.
    """
    if raw_input is None:
        raise InvalidRequestError("Field 'input' is required.")

    if isinstance(raw_input, str):
        if not raw_input:
            raise InvalidRequestError("Field 'input' must not be an empty string.", code="empty_input")
        _validate_utf8(raw_input, "Field 'input'")
        return "texts", [raw_input]

    if not isinstance(raw_input, list):
        raise InvalidRequestError(
            "Field 'input' must be a string, list of strings, list of token IDs, or list of token-ID lists."
        )
    if len(raw_input) == 0:
        raise InvalidRequestError("Field 'input' must not be empty.")

    # List of strings.
    if all(isinstance(item, str) for item in raw_input):
        if len(raw_input) > max_batch_size:
            raise InvalidRequestError(
                f"Batch size {len(raw_input)} exceeds maximum allowed batch size of {max_batch_size}.",
                code="batch_limit_exceeded",
            )
        for idx, item in enumerate(raw_input):
            if not item:
                raise InvalidRequestError(f"input[{idx}] must not be an empty string.", code="empty_input")
            _validate_utf8(item, f"input[{idx}]")
        return "texts", list(raw_input)

    # Single token-ID sequence: list[int].
    if all(_is_int_strict(item) for item in raw_input):
        if any(tok < 0 for tok in raw_input):
            raise InvalidRequestError("Token IDs must be non-negative integers.", code="invalid_token_ids")
        return "token_batches", [list(raw_input)]

    # Batch of token-ID sequences: list[list[int]].
    if all(isinstance(item, list) for item in raw_input):
        if len(raw_input) > max_batch_size:
            raise InvalidRequestError(
                f"Batch size {len(raw_input)} exceeds maximum allowed batch size of {max_batch_size}.",
                code="batch_limit_exceeded",
            )
        batches: list[list[int]] = []
        for idx, seq in enumerate(raw_input):
            if not seq:
                raise InvalidRequestError(
                    f"input[{idx}] must not be an empty token-ID list.",
                    code="invalid_token_ids",
                )
            if not all(_is_int_strict(tok) for tok in seq) or any(tok < 0 for tok in seq):
                raise InvalidRequestError(
                    f"input[{idx}] must be a list of non-negative integer token IDs.",
                    code="invalid_token_ids",
                )
            batches.append(list(seq))
        return "token_batches", batches

    raise InvalidRequestError(
        "Field 'input' must not mix strings and token IDs or contain unsupported element types."
    )


def _decode_token_batches(
    batches: list[list[int]],
    *,
    requested_model: str,
    decoder: TokenDecoder,
) -> list[str]:
    decoded: list[str] = []
    for idx, seq in enumerate(batches):
        if isinstance(decoder, TiktokenDecoder):
            txt = decoder.decode(seq, requested_model, allow_load=False)
        else:
            txt = decoder.decode(seq, requested_model)
        _validate_utf8(txt, f"decoded input[{idx}]")
        decoded.append(txt)
    return decoded


def _fit_and_cast_float32(vec: list[float], target_dims: int | None, info: EmbeddingInfo) -> list[float]:
    native_dims = info.dimensions
    if len(vec) != native_dims:
        raise UpstreamResponseError(
            f"Embedding engine returned {len(vec)} dimensions, expected {native_dims}."
        )
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in vec):
        raise UpstreamResponseError(
            "Embedding engine returned non-finite vector values.",
            code="invalid_embedding_vector",
        )
    if target_dims is not None:
        if target_dims > native_dims:
            raise InvalidRequestError(
                f"Requested dimensions ({target_dims}) exceeds served model native dimensions ({native_dims}); "
                "zero-padding is not supported.",
                code="dimensions_exceed_native",
            )
        if target_dims < native_dims:
            if not info.supports_matryoshka:
                raise InvalidRequestError(
                    f"Served model '{info.model}' does not support shortened output dimensions "
                    f"(native dimensions: {native_dims}).",
                    code="dimensions_shortening_unsupported",
                )
            if target_dims < info.min_dimensions:
                raise InvalidRequestError(
                    f"Requested dimensions ({target_dims}) is below model minimum ({info.min_dimensions}).",
                    code="dimensions_below_minimum",
                )
            vec = vec[:target_dims]
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0.0:
                vec = [x / norm for x in vec]

    # Round-trip through IEEE 754 float32 so float and base64 formats represent identical numbers.
    try:
        packed = struct.pack(f"<{len(vec)}f", *vec)
    except OverflowError as exc:
        raise UpstreamResponseError(
            "Embedding vector value overflows float32 range.",
            code="invalid_embedding_vector",
        ) from exc
    result = list(struct.unpack(f"<{len(vec)}f", packed))
    if not all(math.isfinite(x) for x in result):
        raise UpstreamResponseError(
            "Embedding vector value became non-finite in float32.",
            code="invalid_embedding_vector",
        )
    return result


def _encode_base64_f32(vec: list[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii")


def _build_embedding_items(
    vectors: list[list[float]],
    dimensions: int | None,
    info: EmbeddingInfo,
    encoding_format: str,
) -> list[dict[str, Any]]:
    data_items: list[dict[str, Any]] = []
    for idx, raw_vec in enumerate(vectors):
        vec_f32 = _fit_and_cast_float32(raw_vec, dimensions, info)
        emb_val: Any = _encode_base64_f32(vec_f32) if encoding_format == "base64" else vec_f32
        data_items.append({"object": "embedding", "index": idx, "embedding": emb_val})
    return data_items


@router.get("/v1/embeddings/info")
async def embeddings_info(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    call_logger: CallLogger = request.app.state.call_logger
    decoder: TokenDecoder = request.app.state.token_decoder
    t0 = time.monotonic()

    engine: EmbeddingEngine = registry.require_ready("embeddings")
    info = engine.info()
    loaded_fn = getattr(decoder, "loaded_encodings", None)
    loaded_encodings = loaded_fn() if callable(loaded_fn) else None

    payload: dict[str, Any] = {
        "model": info.model,
        "engine": engine.engine_label,
        "fake": engine.is_fake,
        "dimensions": info.dimensions,
        "supports_matryoshka": info.supports_matryoshka,
        "min_dimensions": info.min_dimensions,
        "max_input_tokens": info.max_input_tokens,
        "supports_input_type": info.supports_input_type,
        "limits": registry.limits_for("embeddings"),
    }
    if loaded_encodings is not None:
        payload["token_id_encodings"] = loaded_encodings

    resp = JSONResponse(payload)
    call_logger.record(
        job="embeddings",
        engine=engine.engine_label,
        model=info.model,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
    )
    mark_call_logged(request)
    return resp


@router.post("/v1/embeddings")
async def create_embeddings(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    decoder: TokenDecoder = request.app.state.token_decoder
    t0 = time.monotonic()

    engine: EmbeddingEngine = registry.require_ready("embeddings")
    info = engine.info()
    deadline_s = effective_deadline(settings.embeddings_deadline_s, request)

    max_body = max(DEFAULT_MAX_JSON_BODY_BYTES, settings.embed_max_total_chars * 4 + 65_536)
    body = await read_json_body(request, max_bytes=max_body)
    if not isinstance(body, dict):
        raise InvalidRequestError("Request body must be a JSON object.")

    unknown = sorted(set(body.keys()) - SUPPORTED_EMBEDDING_FIELDS)
    if unknown:
        raise InvalidRequestError(
            f"Unsupported field(s) for /v1/embeddings: {', '.join(unknown)}.",
            code="unsupported_field",
        )

    requested_model = validate_model_name(body.get("model"))

    raw_fmt = body.get("encoding_format")
    if raw_fmt is None:
        encoding_format = "float"
    elif isinstance(raw_fmt, str) and raw_fmt in ("float", "base64"):
        encoding_format = raw_fmt
    else:
        raise InvalidRequestError(
            f"Unsupported encoding_format {raw_fmt!r}; expected 'float' or 'base64'."
        )

    dimensions = body.get("dimensions")
    if dimensions is not None:
        if not _is_int_strict(dimensions) or dimensions <= 0:
            raise InvalidRequestError("Field 'dimensions' must be a positive integer.")
        if dimensions > info.dimensions:
            raise InvalidRequestError(
                f"Requested dimensions ({dimensions}) exceeds served model native dimensions ({info.dimensions}); "
                "zero-padding is not supported.",
                code="dimensions_exceed_native",
            )
        if dimensions < info.dimensions and not info.supports_matryoshka:
            raise InvalidRequestError(
                f"Served model '{info.model}' does not support shortened output dimensions "
                f"(native dimensions: {info.dimensions}).",
                code="dimensions_shortening_unsupported",
            )
        if dimensions < info.min_dimensions:
            raise InvalidRequestError(
                f"Requested dimensions ({dimensions}) is below model minimum ({info.min_dimensions}).",
                code="dimensions_below_minimum",
            )

    input_type: Literal["query", "document"] | None = body.get("input_type")
    if input_type is not None:
        if input_type not in ("query", "document"):
            raise InvalidRequestError(
                f"Unsupported input_type {input_type!r}; expected 'query' or 'document'."
            )
        if not info.supports_input_type:
            raise InvalidRequestError(
                f"Served model '{info.model}' does not support 'input_type'.",
                code="input_type_unsupported",
            )

    input_kind, validated_input = _classify_and_validate_input(
        body.get("input"),
        max_batch_size=settings.embed_max_batch_size,
    )
    from_token_ids = input_kind == "token_batches"
    deadline_at = time.monotonic() + deadline_s

    def _remaining() -> float:
        rem = deadline_at - time.monotonic()
        if rem <= 0:
            raise DeadlineExceededError("embeddings", deadline_s)
        return rem

    texts: list[str] = []
    total_chars = 0

    try:
        if from_token_ids:
            texts = await run_with_deadline(
                asyncio.to_thread(
                    _decode_token_batches,
                    validated_input,
                    requested_model=requested_model,
                    decoder=decoder,
                ),
                deadline_s=_remaining(),
                job="embeddings",
                request=request,
            )
        else:
            texts = validated_input

        for idx, txt in enumerate(texts):
            if len(txt) > settings.embed_max_item_chars:
                raise InvalidRequestError(
                    f"input[{idx}] length ({len(txt)} chars) exceeds max_item_chars ({settings.embed_max_item_chars}).",
                    code="item_too_long",
                )
            total_chars += len(txt)
        if total_chars > settings.embed_max_total_chars:
            raise InvalidRequestError(
                f"Total batch character length ({total_chars}) exceeds max_total_chars ({settings.embed_max_total_chars}).",
                code="batch_too_long",
            )

        rem = _remaining()
        result = await run_with_deadline(
            engine.embed(texts, input_type=input_type, timeout_s=rem),
            deadline_s=rem,
            job="embeddings",
            request=request,
        )

        if len(result.vectors) != len(texts):
            raise UpstreamResponseError(
                f"Embedding engine returned {len(result.vectors)} vectors for {len(texts)} inputs."
            )

        out_dims = dimensions or info.dimensions
        data_items = await run_with_deadline(
            asyncio.to_thread(_build_embedding_items, result.vectors, dimensions, info, encoding_format),
            deadline_s=_remaining(),
            job="embeddings",
            request=request,
        )

        response_payload: dict[str, Any] = {
            "object": "list",
            "data": data_items,
            "model": result.model,
        }
        if result.prompt_tokens is not None and result.total_tokens is not None:
            response_payload["usage"] = {
                "prompt_tokens": result.prompt_tokens,
                "total_tokens": result.total_tokens,
            }

        headers: dict[str, str] = {}
        adaptations: list[str] = []
        if requested_model and requested_model != result.model:
            adaptations.append(f"model:{requested_model}->{result.model}")
        if from_token_ids:
            adaptations.append("token_ids->text")
        if adaptations:
            headers["X-Gateway-Adapted-Params"] = ",".join(adaptations)

        resp = JSONResponse(response_payload, status_code=200, headers=headers)
    except GatewayError as exc:
        outcome = (
            "timeout"
            if exc.status_code == 504
            else ("cancelled" if exc.status_code == 499 else ("rejected" if 400 <= exc.status_code < 500 else "error"))
        )
        call_logger.record(
            job="embeddings",
            engine=engine.engine_label,
            model=info.model,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome=outcome,
            status_code=exc.status_code,
            sizes={"items": len(texts), "input_chars": total_chars, "token_ids": from_token_ids},
            error_code=exc.code,
        )
        mark_call_logged(request)
        raise
    except Exception as exc:
        call_logger.record(
            job="embeddings",
            engine=engine.engine_label,
            model=info.model,
            duration_ms=(time.monotonic() - t0) * 1000.0,
            outcome="error",
            status_code=502,
            sizes={"items": len(texts), "input_chars": total_chars, "token_ids": from_token_ids},
            error_code="engine_error",
        )
        mark_call_logged(request)
        raise UpstreamResponseError(f"Embedding engine failed ({type(exc).__name__}).", code="engine_error") from exc

    call_logger.record(
        job="embeddings",
        engine=engine.engine_label,
        model=result.model,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={
            "items": len(texts),
            "input_chars": total_chars,
            "dimensions": out_dims,
            "token_ids": from_token_ids,
            "total_tokens": result.total_tokens,
        },
    )
    mark_call_logged(request)
    return resp
