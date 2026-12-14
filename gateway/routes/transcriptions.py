"""Finished recordings interface: sync /v1/audio/transcriptions and async transcription jobs.

Endpoints:
  POST   /v1/audio/transcriptions               Documented subset of OpenAI multipart transcription (size & time limited)
  POST   /v1/audio/transcription-jobs           Start an asynchronous transcription job (multipart upload)
  GET    /v1/audio/transcription-jobs/{id}      Inspect job state (queued, running, succeeded, failed, cancelled)
  GET    /v1/audio/transcription-jobs/{id}/result  Fetch formatted transcript for a succeeded job
  DELETE /v1/audio/transcription-jobs/{id}      Cancel a queued/running job or remove a finished job

Uploaded audio is deleted on every exit path (success, failure, cancellation, graceful
shutdown, and restart recovery, including leftover temporary sync files in ``data/tmp``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import stat
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.datastructures import FormData
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

try:
    from python_multipart.exceptions import FormParserError
except ImportError:  # pragma: no cover
    FormParserError = ValueError  # type: ignore[misc,assignment]

from gateway.auth import require_auth
from gateway.config import Settings
from gateway.engines.base import (
    TranscriptionChunk,
    TranscriptionEngine,
    TranscriptionRequest,
)
from gateway.errors import (
    ClientDisconnectedError,
    ConflictError,
    DeadlineExceededError,
    GatewayError,
    InvalidRequestError,
    NotFoundError,
    PayloadTooLargeError,
    UpstreamResponseError,
)
from gateway.logging import CallLogger
from gateway.runtime import (
    EngineRegistry,
    _await_bounded,
    cancel_tasks_bounded,
    effective_deadline,
    mark_call_logged,
    run_with_deadline,
    validate_model_name,
)

router = APIRouter(dependencies=[Depends(require_auth)])
_logger = logging.getLogger("fireside.transcriptions")

VALID_RESPONSE_FORMATS: frozenset[str] = frozenset({"json", "verbose_json", "text"})
VALID_GRANULARITIES: frozenset[str] = frozenset({"segment", "word"})
KNOWN_FORM_FIELDS: frozenset[str] = frozenset(
    {
        "file",
        "model",
        "language",
        "candidate_languages",
        "phrase_list",
        "diarize",
        "min_speakers",
        "max_speakers",
        "response_format",
        "timestamp_granularities",
        "timestamp_granularities[]",
        "display_name",
    }
)
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_CANDIDATE_LANGUAGES = 10
MAX_PHRASE_LIST = 500
_UPLOAD_CHUNK_BYTES = 65_536
_MULTIPART_OVERHEAD_BYTES = 256 * 1024
_SYNC_JOB_HINT = "Use POST /v1/audio/transcription-jobs for longer recordings."
_JOB_SIZE_HINT = "Split the recording into smaller files or raise FS_TRANSCRIPTION_JOB_MAX_BYTES."


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    # Retry briefly on Windows where antivirus or file indexers can hold the target file momentarily.
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                _safe_unlink(tmp)
                raise
            time.sleep(0.01)


def _safe_unlink(path: Path | None) -> bool:
    if path is None:
        return True
    try:
        if path.exists():
            path.unlink()
        return True
    except OSError as exc:
        _logger.warning("Failed to remove temporary file: %s", type(exc).__name__)
        return False


async def _safe_aclose(it: Any, *, timeout_s: float = 0.15) -> None:
    aclose = getattr(it, "aclose", None)
    if callable(aclose):
        try:
            await _await_bounded(aclose(), timeout_s=timeout_s, cancel_timeout_s=0.1)
        except Exception:
            pass


def _is_link_or_reparse(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if reparse and (attrs & reparse):
            return True
    except OSError:
        return True
    return False


async def _anext_chunk(it: AsyncIterator[TranscriptionChunk]) -> TranscriptionChunk:
    return await anext(it)


class _UploadTooLarge(MultiPartException):
    """Raised inside multipart parsing as soon as uploaded bytes exceed the configured cap."""

    def __init__(self, max_bytes: int, hint: str) -> None:
        super().__init__(f"Uploaded audio exceeds limit of {max_bytes} bytes. {hint}")
        self.max_bytes = max_bytes
        self.hint = hint


class _BoundedMultiPartParser(MultiPartParser):
    """Starlette MultiPartParser subclass that stops reading once uploaded file bytes exceed the cap.

    At most the configured file limit is spooled before rejecting an oversize upload
    (requests with an oversize Content-Length header are rejected before parsing).
    """

    def __init__(
        self,
        headers: Any,
        stream: Any,
        *,
        max_file_bytes: int,
        hint: str,
        max_files: int = 2,
        max_fields: int = 600,
        max_part_size: int = 256 * 1024,
    ) -> None:
        super().__init__(
            headers,
            stream,
            max_files=max_files,
            max_fields=max_fields,
            max_part_size=max_part_size,
        )
        self._max_file_bytes = max_file_bytes
        self._hint = hint
        self._file_bytes_seen = 0

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.file is not None:
            self._file_bytes_seen += end - start
            if self._file_bytes_seen > self._max_file_bytes:
                raise _UploadTooLarge(self._max_file_bytes, self._hint)
        super().on_part_data(data, start, end)


async def _parse_bounded_multipart(
    request: Request,
    *,
    max_file_bytes: int,
    hint: str,
    deadline_s: float | None = None,
    job: str = "transcription",
) -> FormData:
    """Parse a multipart upload enforcing ``max_file_bytes`` and optional ``deadline_s`` while streaming."""
    ct = request.headers.get("content-type", "")
    if "multipart/form-data" not in ct.lower():
        raise InvalidRequestError("Request must be multipart/form-data.")

    max_raw_bytes = max_file_bytes + _MULTIPART_OVERHEAD_BYTES
    raw_cl = request.headers.get("content-length")
    if raw_cl is not None and raw_cl.strip():
        try:
            cl_val = int(raw_cl.strip())
        except ValueError:
            cl_val = -1
        if cl_val > max_raw_bytes:
            raise PayloadTooLargeError(
                f"Uploaded audio exceeds limit of {max_file_bytes} bytes. {hint}",
                code="audio_too_large",
            )

    async def _bounded_stream() -> AsyncIterator[bytes]:
        raw_seen = 0
        async for chunk in request.stream():
            if chunk:
                raw_seen += len(chunk)
                if raw_seen > max_raw_bytes:
                    raise _UploadTooLarge(max_file_bytes, hint)
            yield chunk

    parser = _BoundedMultiPartParser(
        request.headers,
        _bounded_stream(),
        max_file_bytes=max_file_bytes,
        hint=hint,
    )

    async def _do_parse() -> FormData:
        try:
            return await parser.parse()
        except BaseException:
            # Starlette's MultiPartParser.parse() closes spooled files only on MultiPartException;
            # also close them on cancellation or unexpected errors.
            for f in parser._files_to_close_on_error:
                try:
                    f.close()
                except Exception:
                    pass
            raise

    try:
        if deadline_s is None:
            return await _do_parse()
        parse_task = asyncio.create_task(_do_parse())
        try:
            done, _ = await asyncio.wait({parse_task}, timeout=deadline_s)
            if parse_task in done:
                return parse_task.result()
            await cancel_tasks_bounded([parse_task], timeout_s=0.5)
            raise DeadlineExceededError(job, deadline_s, hint=hint)
        except asyncio.CancelledError:
            await cancel_tasks_bounded([parse_task], timeout_s=0.5)
            raise
    except ClientDisconnect as exc:
        raise ClientDisconnectedError(job) from exc
    except _UploadTooLarge as exc:
        raise PayloadTooLargeError(
            f"Uploaded audio exceeds limit of {exc.max_bytes} bytes. {exc.hint}",
            code="audio_too_large",
        ) from exc
    except (MultiPartException, FormParserError) as exc:
        msg = getattr(exc, "message", None) or str(exc) or "malformed multipart body"
        raise InvalidRequestError(f"Invalid multipart/form-data request: {msg}") from exc


def _validate_form_utf8(text: str, field_name: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidRequestError(
            f"Form field '{field_name}' contains invalid Unicode surrogate characters.",
            code="invalid_unicode",
        ) from exc


def _parse_bool_form(raw: Any, default: bool, field_name: str) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise InvalidRequestError(f"Form field '{field_name}' must be a boolean ('true' or 'false').")


def _parse_optional_int(raw: Any, field_name: str) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = int(str(raw).strip())
    except ValueError as exc:
        raise InvalidRequestError(f"Form field '{field_name}' must be a positive integer.") from exc
    if val <= 0:
        raise InvalidRequestError(f"Form field '{field_name}' must be a positive integer.")
    return val


def _parse_string_list_values(raw_values: list[Any], field_name: str, max_items: int, *, sep: str = ",") -> list[str]:
    items: list[str] = []
    for raw in raw_values:
        if raw is None:
            continue
        if not isinstance(raw, str):
            raise InvalidRequestError(f"Form field '{field_name}' must be a text field, not a file upload.")
        _validate_form_utf8(raw, field_name)
        text = raw.strip()
        if not text:
            continue
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except (ValueError, RecursionError) as exc:
                raise InvalidRequestError(f"Form field '{field_name}' is not valid JSON.") from exc
            if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
                raise InvalidRequestError(f"Form field '{field_name}' must be a JSON array of strings.")
            for x in parsed:
                _validate_form_utf8(x, field_name)
                if x.strip():
                    items.append(x.strip())
        else:
            items.extend(part.strip() for part in text.split(sep) if part.strip())
    if len(items) > max_items:
        raise InvalidRequestError(
            f"Form field '{field_name}' has {len(items)} items; maximum is {max_items}."
        )
    return items


@dataclass(slots=True)
class ParsedTranscriptionForm:
    language: str | None
    candidate_languages: list[str]
    phrase_list: list[str]
    diarize: bool
    min_speakers: int | None
    max_speakers: int | None
    response_format: str
    word_timestamps: bool
    segment_timestamps: bool
    display_name: str


def _parse_form_options(
    form: FormData,
    *,
    default_response_format: str = "json",
    allow_display_name: bool = False,
) -> ParsedTranscriptionForm:
    allowed_fields = KNOWN_FORM_FIELDS if allow_display_name else (KNOWN_FORM_FIELDS - {"display_name"})
    unknown = sorted({key for key, _ in form.multi_items() if key not in allowed_fields})
    if unknown:
        raise InvalidRequestError(
            f"Unsupported form field(s): {', '.join(unknown)}.",
            code="unsupported_field",
        )

    for key, val in form.multi_items():
        if key != "file" and not isinstance(val, str):
            raise InvalidRequestError(f"Form field '{key}' must be a text field, not a file upload.")

    for single_field in ("file", "model", "language", "diarize", "min_speakers", "max_speakers", "response_format", "display_name"):
        vals = form.getlist(single_field)
        if len(vals) > 1:
            raise InvalidRequestError(
                f"Form field '{single_field}' must not be repeated.",
                code="duplicate_field",
            )

    # OpenAI clients require a model name. The single configured local speech engine serves it.
    validate_model_name(form.get("model"))
    raw_lang = form.get("language")
    if isinstance(raw_lang, str):
        _validate_form_utf8(raw_lang, "language")
    language = raw_lang.strip() if isinstance(raw_lang, str) and raw_lang.strip() else None

    candidate_languages = _parse_string_list_values(
        form.getlist("candidate_languages"), "candidate_languages", MAX_CANDIDATE_LANGUAGES, sep=","
    )
    phrase_list = _parse_string_list_values(
        form.getlist("phrase_list"), "phrase_list", MAX_PHRASE_LIST, sep="\n"
    )
    diarize = _parse_bool_form(form.get("diarize"), False, "diarize")
    min_speakers = _parse_optional_int(form.get("min_speakers"), "min_speakers")
    max_speakers = _parse_optional_int(form.get("max_speakers"), "max_speakers")
    if not diarize and (min_speakers is not None or max_speakers is not None):
        raise InvalidRequestError(
            "Options 'min_speakers' and 'max_speakers' require 'diarize=true'.",
            code="incompatible_options",
        )
    if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
        raise InvalidRequestError("min_speakers must be less than or equal to max_speakers.")

    raw_fmt = form.get("response_format")
    fmt = raw_fmt.strip().lower() if isinstance(raw_fmt, str) and raw_fmt.strip() else default_response_format
    if fmt not in VALID_RESPONSE_FORMATS:
        raise InvalidRequestError(
            f"Unsupported response_format {fmt!r}; expected one of: json, verbose_json, text."
        )

    granularities: list[str] = []
    for key in ("timestamp_granularities[]", "timestamp_granularities"):
        for val in form.getlist(key):
            s = str(val).strip().lower()
            if s:
                granularities.append(s)
    for g in granularities:
        if g not in VALID_GRANULARITIES:
            raise InvalidRequestError(
                f"Unsupported timestamp_granularity {g!r}; expected 'segment' or 'word'."
            )

    if fmt in ("json", "text") and (diarize or granularities):
        raise InvalidRequestError(
            "Options 'diarize' and 'timestamp_granularities' require response_format 'verbose_json'.",
            code="incompatible_options",
        )

    word_ts = "word" in granularities
    seg_ts = ("segment" in granularities) or (fmt == "verbose_json")
    raw_display = form.get("display_name")
    if isinstance(raw_display, str):
        _validate_form_utf8(raw_display, "display_name")
        display_name = raw_display.strip()
    else:
        display_name = ""
    if len(display_name) > 120:
        raise InvalidRequestError("Form field 'display_name' must be at most 120 characters.")

    return ParsedTranscriptionForm(
        language=language,
        candidate_languages=candidate_languages,
        phrase_list=phrase_list,
        diarize=diarize,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        response_format=fmt,
        word_timestamps=word_ts,
        segment_timestamps=seg_ts,
        display_name=display_name,
    )


async def _save_upload_bounded(upload: Any, dst: Path, max_bytes: int, *, hint: str) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with dst.open("wb") as fh:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise PayloadTooLargeError(
                        f"Uploaded audio exceeds limit of {max_bytes} bytes. {hint}",
                        code="audio_too_large",
                    )
                fh.write(chunk)
    except BaseException:
        _safe_unlink(dst)
        raise
    finally:
        if hasattr(upload, "close"):
            try:
                await upload.close()
            except Exception:
                pass
    if written == 0:
        _safe_unlink(dst)
        raise InvalidRequestError("Uploaded audio file is empty.")
    return written


def _assemble_transcript_dict(chunks: list[TranscriptionChunk], opts: ParsedTranscriptionForm) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    all_words: list[dict[str, Any]] = []
    speakers_seen: list[str] = []
    text_parts: list[str] = []
    detected_lang: str | None = opts.language
    duration_s = 0.0
    model_name = ""

    seg_id = 0
    for chunk in chunks:
        duration_s = max(duration_s, float(chunk.audio_duration_s))
        if chunk.language and not detected_lang:
            detected_lang = chunk.language
        if chunk.model:
            model_name = chunk.model
        for seg in chunk.segments:
            text_parts.append(seg.text)
            if seg.speaker and seg.speaker not in speakers_seen:
                speakers_seen.append(seg.speaker)
            seg_dict: dict[str, Any] = {
                "id": seg_id,
                "start": round(seg.start_s, 3),
                "end": round(seg.end_s, 3),
                "text": seg.text,
            }
            if seg.speaker is not None:
                seg_dict["speaker"] = seg.speaker
            if seg.language is not None:
                seg_dict["language"] = seg.language
            if seg.confidence is not None:
                seg_dict["confidence"] = round(seg.confidence, 4)
            segments.append(seg_dict)
            seg_id += 1

            for w in seg.words:
                w_dict: dict[str, Any] = {
                    "word": w.word,
                    "start": round(w.start_s, 3),
                    "end": round(w.end_s, 3),
                }
                if w.confidence is not None:
                    w_dict["confidence"] = round(w.confidence, 4)
                if w.speaker is not None:
                    w_dict["speaker"] = w.speaker
                all_words.append(w_dict)

    return {
        "task": "transcribe",
        "text": " ".join(p.strip() for p in text_parts if p.strip()),
        "language": detected_lang,
        "duration": round(duration_s, 3),
        "model": model_name,
        "segments": segments,
        "words": all_words,
        "speakers": speakers_seen,
    }


def _format_transcript_response(
    assembled: dict[str, Any],
    *,
    response_format: str,
    include_words: bool,
    include_segments: bool,
) -> Response:
    if response_format == "text":
        return PlainTextResponse(assembled["text"])
    if response_format == "json":
        return JSONResponse({"text": assembled["text"]})

    # verbose_json
    out: dict[str, Any] = {
        "task": "transcribe",
        "language": assembled["language"],
        "duration": assembled["duration"],
        "text": assembled["text"],
    }
    if assembled.get("model"):
        out["model"] = assembled["model"]
    if include_segments:
        out["segments"] = assembled["segments"]
    if include_words:
        out["words"] = assembled["words"]
    if assembled.get("speakers"):
        out["speakers"] = assembled["speakers"]
    return JSONResponse(out)


@dataclass
class _JobRuntime:
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    active_task: asyncio.Task[None] | None = None


class TranscriptionJobManager:
    """Manages asynchronous transcription jobs, disk persistence, cancellation, and restart recovery."""

    def __init__(self, settings: Settings, registry: EngineRegistry, call_logger: CallLogger) -> None:
        self._settings = settings
        self._registry = registry
        self._call_logger = call_logger
        self._jobs: dict[str, dict[str, Any]] = {}
        self._runtimes: dict[str, _JobRuntime] = {}
        self._pending_unlinks: set[Path] = set()
        self._queue: asyncio.Queue[str] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping: bool = False

    def _unlink_or_defer(self, path: Path) -> None:
        if _safe_unlink(path):
            self._pending_unlinks.discard(path)
        else:
            self._pending_unlinks.add(path)

    def _retry_pending_unlinks(self) -> None:
        for path in list(self._pending_unlinks):
            if _safe_unlink(path):
                self._pending_unlinks.discard(path)

    @property
    def jobs_root(self) -> Path:
        return self._settings.resolved_data_dir() / "transcription_jobs"

    @property
    def sync_tmp_root(self) -> Path:
        return self._settings.resolved_data_dir() / "tmp"

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_root / job_id

    def _job_file(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def _audio_file(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "audio.bin"

    def _result_file(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "result.json"

    def _persist(self, job: dict[str, Any]) -> None:
        _atomic_write_json(self._job_file(job["id"]), job)

    def _persist_best_effort(self, job: dict[str, Any]) -> None:
        try:
            self._persist(job)
        except OSError as exc:
            _logger.warning("Failed to persist job metadata: %s", type(exc).__name__)

    def recover_from_disk(self) -> None:
        """Clean stray sync temp audio and recover persisted jobs on startup."""
        # Sweep leftover sync upload files from an unclean shutdown/crash.
        tmp_root = self.sync_tmp_root
        if tmp_root.exists() and not _is_link_or_reparse(tmp_root):
            for tmp_entry in tmp_root.iterdir():
                if (
                    not _is_link_or_reparse(tmp_entry)
                    and tmp_entry.is_file()
                    and tmp_entry.name.startswith("sync_")
                    and tmp_entry.name.endswith(".bin")
                ):
                    _safe_unlink(tmp_entry)

        root = self.jobs_root
        if not root.exists() or _is_link_or_reparse(root):
            return
        for entry in root.iterdir():
            if _is_link_or_reparse(entry) or not entry.is_dir():
                continue
            if not _SAFE_JOB_ID_RE.fullmatch(entry.name):
                continue
            job_path = entry / "job.json"
            audio_path = entry / "audio.bin"
            # Always clean up any stray uploaded audio left behind across a restart.
            _safe_unlink(audio_path)
            if not job_path.exists():
                try:
                    shutil.rmtree(entry)
                except OSError as exc:
                    _logger.warning("Failed to sweep orphan job directory: %s", type(exc).__name__)
                continue
            try:
                with job_path.open("r", encoding="utf-8") as fh:
                    job = json.load(fh)
            except Exception:
                continue
            if not isinstance(job, dict) or job.get("id") != entry.name:
                continue
            if job.get("status") in ("queued", "running"):
                now = _utc_now_iso()
                job["status"] = "failed"
                job["updated_at"] = now
                job["finished_at"] = now
                job["error"] = {
                    "code": "interrupted_by_restart",
                    "message": "Job was interrupted by gateway restart before completion.",
                }
                self._persist_best_effort(job)
            self._jobs[job["id"]] = job

    def start(self) -> None:
        self._stopping = False
        if self._worker_task is not None and not self._worker_task.done():
            return
        if self._queue is None:
            self._queue = asyncio.Queue()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="transcription-job-worker")

    async def stop(self) -> None:
        self._stopping = True
        active_tasks = [
            rt.active_task
            for rt in self._runtimes.values()
            if rt.active_task is not None and not rt.active_task.done()
        ]
        if active_tasks:
            await cancel_tasks_bounded(active_tasks, timeout_s=1.0)
        worker_task = self._worker_task
        if worker_task is not None and not worker_task.done():
            await cancel_tasks_bounded([worker_task], timeout_s=0.5)
        self._worker_task = None
        self._queue = None

        # Remove uploaded audio of any queued or interrupted jobs immediately on graceful shutdown.
        self._retry_pending_unlinks()
        now = _utc_now_iso()
        for job_id, job in list(self._jobs.items()):
            self._unlink_or_defer(self._audio_file(job_id))
            if job.get("status") in ("queued", "running"):
                job["status"] = "failed"
                job["updated_at"] = now
                job["finished_at"] = now
                job["error"] = {
                    "code": "interrupted_by_shutdown",
                    "message": "Job was interrupted by gateway shutdown before completion.",
                }
                self._persist_best_effort(job)

    def public_view(self, job: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": job["id"],
            "status": job["status"],
            "display_name": job.get("display_name") or "",
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "progress": job.get("progress", 0.0),
            "chunks_completed": job.get("chunks_completed", 0),
            "error": job.get("error"),
            "options": job.get("options") or {},
        }

    def get_job(self, job_id: str) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise NotFoundError(f"Transcription job '{job_id}' not found.")
        return job

    async def submit(self, upload: Any, opts: ParsedTranscriptionForm) -> dict[str, Any]:
        self._registry.require_ready("transcription")
        job_id = uuid.uuid4().hex
        job_dir = self._job_dir(job_id)
        audio_path = self._audio_file(job_id)
        try:
            audio_bytes = await _save_upload_bounded(
                upload,
                audio_path,
                self._settings.transcription_job_max_bytes,
                hint=_JOB_SIZE_HINT,
            )

            now = _utc_now_iso()
            job: dict[str, Any] = {
                "id": job_id,
                "status": "queued",
                "display_name": opts.display_name,
                "created_at": now,
                "updated_at": now,
                "started_at": None,
                "finished_at": None,
                "progress": 0.0,
                "chunks_completed": 0,
                "audio_bytes": audio_bytes,
                "error": None,
                "options": {
                    "language": opts.language,
                    "candidate_languages": opts.candidate_languages,
                    "phrase_list": opts.phrase_list,
                    "diarize": opts.diarize,
                    "min_speakers": opts.min_speakers,
                    "max_speakers": opts.max_speakers,
                    "response_format": opts.response_format,
                    "word_timestamps": opts.word_timestamps,
                    "segment_timestamps": opts.segment_timestamps,
                },
            }
            self._persist(job)
            self._jobs[job_id] = job
            self._runtimes[job_id] = _JobRuntime()

            if self._queue is None or self._worker_task is None or self._worker_task.done():
                self.start()
            assert self._queue is not None
            await self._queue.put(job_id)
            return self.public_view(job)
        except BaseException:
            self._jobs.pop(job_id, None)
            self._runtimes.pop(job_id, None)
            _safe_unlink(audio_path)
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
            raise

    async def cancel_or_delete(self, job_id: str) -> tuple[bool, dict[str, Any] | None]:
        """Cancel a queued/running job (returns (False, job_view)), or delete a terminal job (returns (True, None))."""
        self._retry_pending_unlinks()
        job = self.get_job(job_id)
        if job["status"] in ("queued", "running"):
            rt = self._runtimes.get(job_id)
            if rt is not None:
                rt.cancel_event.set()
                if rt.active_task is not None and not rt.active_task.done():
                    await cancel_tasks_bounded([rt.active_task], timeout_s=1.0)

            now = _utc_now_iso()
            job["status"] = "cancelled"
            job["updated_at"] = now
            job["finished_at"] = now
            job["error"] = {"code": "cancelled", "message": "Job cancelled by caller."}
            self._persist_best_effort(job)
            self._unlink_or_defer(self._audio_file(job_id))
            _safe_unlink(self._result_file(job_id))
            return False, self.public_view(job)

        # Already terminal: purge metadata and result directory; keep listed if removal fails.
        job_dir = self._job_dir(job_id)
        if job_dir.exists():
            try:
                shutil.rmtree(job_dir)
            except OSError as exc:
                _logger.warning("Failed to remove transcription job directory: %s", type(exc).__name__)
                raise GatewayError(
                    "Unable to delete transcription job files from disk.",
                    status_code=500,
                    code="delete_failed",
                ) from exc
        self._jobs.pop(job_id, None)
        self._runtimes.pop(job_id, None)
        return True, None

    def load_result(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job["status"] != "succeeded":
            raise ConflictError(
                f"Result unavailable: job '{job_id}' has status '{job['status']}'.",
                code=f"job_{job['status']}",
            )
        res_path = self._result_file(job_id)
        if not res_path.exists():
            raise NotFoundError(f"Transcript result file for job '{job_id}' is missing.")
        with res_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    async def _worker_loop(self) -> None:
        queue = self._queue
        assert queue is not None
        while not self._stopping:
            self._retry_pending_unlinks()
            job_id = await queue.get()
            try:
                if self._stopping:
                    self._unlink_or_defer(self._audio_file(job_id))
                    break
                await self._run_one_job(job_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Worker loop must never die on an unexpected error in one job.
                _logger.warning("Unexpected transcription worker failure: %s", type(exc).__name__)
                self._unlink_or_defer(self._audio_file(job_id))
                job = self._jobs.get(job_id)
                if job is not None and job.get("status") in ("queued", "running"):
                    now = _utc_now_iso()
                    job["status"] = "failed"
                    job["updated_at"] = now
                    job["finished_at"] = now
                    job["error"] = {"code": "internal_error", "message": "Unexpected worker failure."}
                    self._persist_best_effort(job)
            finally:
                self._retry_pending_unlinks()
                queue.task_done()

    async def _run_one_job(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            _safe_unlink(self._audio_file(job_id))
            return

        rt = self._runtimes.setdefault(job_id, _JobRuntime())
        audio_path = self._audio_file(job_id)
        if rt.cancel_event.is_set() or job["status"] == "cancelled" or self._stopping:
            _safe_unlink(audio_path)
            return

        t0 = time.monotonic()
        now = _utc_now_iso()
        job["status"] = "running"
        job["started_at"] = now
        job["updated_at"] = now
        self._persist_best_effort(job)

        engine_label = self._registry.engine_label("transcription")
        outcome = "ok"
        status_code = 200
        error_code: str | None = None
        model_name = ""

        try:
            engine: TranscriptionEngine = self._registry.require_ready("transcription")
            engine_label = engine.engine_label
            opt_dict = job["options"]
            opts = ParsedTranscriptionForm(
                language=opt_dict.get("language"),
                candidate_languages=list(opt_dict.get("candidate_languages") or []),
                phrase_list=list(opt_dict.get("phrase_list") or []),
                diarize=bool(opt_dict.get("diarize", False)),
                min_speakers=opt_dict.get("min_speakers"),
                max_speakers=opt_dict.get("max_speakers"),
                response_format=str(opt_dict.get("response_format") or "verbose_json"),
                word_timestamps=bool(opt_dict.get("word_timestamps", False)),
                segment_timestamps=bool(opt_dict.get("segment_timestamps", True)),
                display_name=str(job.get("display_name") or ""),
            )
            req = TranscriptionRequest(
                audio_path=str(audio_path),
                language=opts.language,
                candidate_languages=opts.candidate_languages,
                phrase_list=opts.phrase_list,
                diarize=opts.diarize,
                min_speakers=opts.min_speakers,
                max_speakers=opts.max_speakers,
                word_timestamps=opts.word_timestamps,
            )

            chunks: list[TranscriptionChunk] = []
            deadline_s = self._settings.transcription_job_deadline_s
            deadline_at = time.monotonic() + deadline_s

            async def _consume() -> None:
                chunk_iter = engine.transcribe_chunks(req)
                last_next_task: asyncio.Task[TranscriptionChunk] | None = None
                try:
                    while True:
                        if rt.cancel_event.is_set() or self._stopping:
                            return
                        rem = deadline_at - time.monotonic()
                        if rem <= 0:
                            raise DeadlineExceededError("transcription_job", deadline_s)
                        next_task = asyncio.create_task(_anext_chunk(chunk_iter))
                        last_next_task = next_task
                        try:
                            done, _ = await asyncio.wait({next_task}, timeout=rem)
                            if next_task not in done:
                                await cancel_tasks_bounded([next_task], timeout_s=0.5)
                                raise DeadlineExceededError("transcription_job", deadline_s)
                            try:
                                chunk = next_task.result()
                            except StopAsyncIteration:
                                break
                        except asyncio.CancelledError:
                            if not next_task.done():
                                next_task.cancel()
                            try:
                                # Give the engine task its full grace within cancel_or_delete/stop's 1.0s bound.
                                await cancel_tasks_bounded([next_task], timeout_s=0.8)
                            except asyncio.CancelledError:
                                pass
                            raise

                        if rt.cancel_event.is_set() or self._stopping:
                            return
                        chunks.append(chunk)
                        job["chunks_completed"] = len(chunks)
                        if chunk.total_chunks and chunk.total_chunks > 0:
                            job["progress"] = round(min(0.99, len(chunks) / chunk.total_chunks), 3)
                        job["updated_at"] = _utc_now_iso()
                        self._persist_best_effort(job)
                finally:
                    if last_next_task is None or last_next_task.done():
                        await _safe_aclose(chunk_iter, timeout_s=0.15)

            task = asyncio.create_task(_consume(), name=f"transcription-job-{job_id}")
            rt.active_task = task
            try:
                await task
            except asyncio.CancelledError:
                if not task.done():
                    await cancel_tasks_bounded([task], timeout_s=0.9)
                if self._stopping:
                    outcome = "cancelled"
                    status_code = 499
                    error_code = "shutdown"
                    raise
                if rt.cancel_event.is_set():
                    outcome = "cancelled"
                    status_code = 499
                    error_code = "cancelled"
                    now_end = _utc_now_iso()
                    job["status"] = "cancelled"
                    job["updated_at"] = now_end
                    job["finished_at"] = now_end
                    job["error"] = {"code": "cancelled", "message": "Job cancelled by caller."}
                    if job_id in self._jobs:
                        self._persist_best_effort(job)
                    return
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling() == 0:
                    # The engine itself raised CancelledError while the worker was not cancelled.
                    outcome = "error"
                    status_code = 500
                    error_code = "engine_error"
                    now_end = _utc_now_iso()
                    job["status"] = "failed"
                    job["updated_at"] = now_end
                    job["finished_at"] = now_end
                    job["error"] = {"code": "engine_error", "message": "Transcription cancelled unexpectedly by engine."}
                    self._persist_best_effort(job)
                    return
                outcome = "cancelled"
                status_code = 499
                error_code = "shutdown"
                raise
            finally:
                rt.active_task = None

            if self._stopping:
                outcome = "cancelled"
                status_code = 499
                error_code = "shutdown"
                return

            if rt.cancel_event.is_set() or job["status"] == "cancelled":
                outcome = "cancelled"
                status_code = 499
                error_code = "cancelled"
                now_end = _utc_now_iso()
                job["status"] = "cancelled"
                job["updated_at"] = now_end
                job["finished_at"] = now_end
                job["error"] = {"code": "cancelled", "message": "Job cancelled by caller."}
                if job_id in self._jobs:
                    self._persist_best_effort(job)
                return

            assembled = _assemble_transcript_dict(chunks, opts)
            model_name = str(assembled.get("model") or "")
            _atomic_write_json(self._result_file(job_id), assembled)
            now_end = _utc_now_iso()
            job["status"] = "succeeded"
            job["progress"] = 1.0
            job["updated_at"] = now_end
            job["finished_at"] = now_end
            job["error"] = None
            self._persist(job)
        except GatewayError as exc:
            if rt.cancel_event.is_set() or job.get("status") == "cancelled":
                outcome = "cancelled"
                status_code = 499
                error_code = "cancelled"
            else:
                outcome = "timeout" if exc.status_code == 504 else "error"
                status_code = exc.status_code
                error_code = exc.code
                now_end = _utc_now_iso()
                job["status"] = "failed"
                job["updated_at"] = now_end
                job["finished_at"] = now_end
                job["error"] = {"code": exc.code, "message": exc.message}
                self._persist_best_effort(job)
        except Exception as exc:
            if rt.cancel_event.is_set() or job.get("status") == "cancelled":
                outcome = "cancelled"
                status_code = 499
                error_code = "cancelled"
            else:
                outcome = "error"
                status_code = 500
                error_code = "engine_error"
                now_end = _utc_now_iso()
                job["status"] = "failed"
                job["updated_at"] = now_end
                job["finished_at"] = now_end
                job["error"] = {"code": "engine_error", "message": f"Transcription failed ({type(exc).__name__})."}
                self._persist_best_effort(job)
        finally:
            # Uploaded audio is removed on every path: succeeded, failed, cancelled, or shutdown.
            self._unlink_or_defer(audio_path)
            self._retry_pending_unlinks()
            self._call_logger.record(
                job="transcription_job",
                engine=engine_label,
                model=model_name or None,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome=outcome,
                status_code=status_code,
                sizes={
                    "audio_bytes": job.get("audio_bytes", 0),
                    "chunks": job.get("chunks_completed", 0),
                },
                error_code=error_code,
            )


@router.post("/v1/audio/transcriptions")
async def sync_transcription(request: Request) -> Response:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    call_logger: CallLogger = request.app.state.call_logger
    t0 = time.monotonic()

    engine: TranscriptionEngine = registry.require_ready("transcription")
    deadline_s = effective_deadline(settings.transcription_sync_deadline_s, request)
    deadline_at = time.monotonic() + deadline_s

    form = await _parse_bounded_multipart(
        request,
        max_file_bytes=settings.transcription_sync_max_bytes,
        hint=_SYNC_JOB_HINT,
        deadline_s=deadline_s,
        job="transcription",
    )
    tmp_path = settings.resolved_data_dir() / "tmp" / f"sync_{uuid.uuid4().hex}.bin"
    audio_bytes = 0
    try:
        try:
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise InvalidRequestError("Multipart field 'file' is required.")

            opts = _parse_form_options(form, default_response_format="json", allow_display_name=False)
            audio_bytes = await _save_upload_bounded(
                upload,
                tmp_path,
                settings.transcription_sync_max_bytes,
                hint=_SYNC_JOB_HINT,
            )
        finally:
            await form.close()

        req = TranscriptionRequest(
            audio_path=str(tmp_path),
            language=opts.language,
            candidate_languages=opts.candidate_languages,
            phrase_list=opts.phrase_list,
            diarize=opts.diarize,
            min_speakers=opts.min_speakers,
            max_speakers=opts.max_speakers,
            word_timestamps=opts.word_timestamps,
        )

        async def _run_sync() -> list[TranscriptionChunk]:
            out_chunks: list[TranscriptionChunk] = []
            it = engine.transcribe_chunks(req)
            try:
                async for chunk in it:
                    out_chunks.append(chunk)
                return out_chunks
            finally:
                await _safe_aclose(it)

        rem = deadline_at - time.monotonic()
        try:
            if rem <= 0:
                raise DeadlineExceededError("transcription", deadline_s, hint=_SYNC_JOB_HINT)
            chunks = await run_with_deadline(
                _run_sync(),
                deadline_s=rem,
                job="transcription",
                request=request,
                deadline_hint=_SYNC_JOB_HINT,
                reported_deadline_s=deadline_s,
            )
        except GatewayError as exc:
            outcome = "timeout" if exc.status_code == 504 else ("cancelled" if exc.status_code == 499 else "error")
            call_logger.record(
                job="transcription",
                engine=engine.engine_label,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome=outcome,
                status_code=exc.status_code,
                sizes={"audio_bytes": audio_bytes, "diarize": opts.diarize},
                error_code=exc.code,
            )
            mark_call_logged(request)
            raise
        except Exception as exc:
            call_logger.record(
                job="transcription",
                engine=engine.engine_label,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                outcome="error",
                status_code=502,
                sizes={"audio_bytes": audio_bytes, "diarize": opts.diarize},
                error_code="engine_error",
            )
            mark_call_logged(request)
            raise UpstreamResponseError(f"Transcription engine failed ({type(exc).__name__}).", code="engine_error") from exc
    finally:
        # Remove uploaded audio on every path, including cancellation while closing the form.
        _safe_unlink(tmp_path)

    assembled = _assemble_transcript_dict(chunks, opts)
    resp = _format_transcript_response(
        assembled,
        response_format=opts.response_format,
        include_words=opts.word_timestamps,
        include_segments=opts.segment_timestamps,
    )
    call_logger.record(
        job="transcription",
        engine=engine.engine_label,
        model=str(assembled.get("model") or "") or None,
        duration_ms=(time.monotonic() - t0) * 1000.0,
        outcome="ok",
        status_code=200,
        sizes={
            "audio_bytes": audio_bytes,
            "audio_s": assembled["duration"],
            "segments": len(assembled["segments"]),
            "diarize": opts.diarize,
        },
    )
    mark_call_logged(request)
    return resp


@router.post("/v1/audio/transcription-jobs", status_code=201)
async def create_transcription_job(request: Request) -> JSONResponse:
    registry: EngineRegistry = request.app.state.registry
    settings: Settings = request.app.state.settings
    manager: TranscriptionJobManager = request.app.state.transcription_jobs

    # Check engine readiness BEFORE accepting and buffering the upload.
    registry.require_ready("transcription")

    form = await _parse_bounded_multipart(
        request,
        max_file_bytes=settings.transcription_job_max_bytes,
        hint=_JOB_SIZE_HINT,
        deadline_s=None,
        job="transcription_job",
    )
    try:
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise InvalidRequestError("Multipart field 'file' is required.")

        opts = _parse_form_options(form, default_response_format="verbose_json", allow_display_name=True)
        job_view = await manager.submit(upload, opts)
    finally:
        await form.close()

    location = f"/v1/audio/transcription-jobs/{job_view['id']}"
    return JSONResponse(job_view, status_code=201, headers={"Location": location})


@router.get("/v1/audio/transcription-jobs/{job_id}")
async def get_transcription_job(job_id: str, request: Request) -> JSONResponse:
    manager: TranscriptionJobManager = request.app.state.transcription_jobs
    job = manager.get_job(job_id)
    return JSONResponse(manager.public_view(job), status_code=200)


@router.get("/v1/audio/transcription-jobs/{job_id}/result")
async def get_transcription_job_result(job_id: str, request: Request) -> Response:
    manager: TranscriptionJobManager = request.app.state.transcription_jobs
    job = manager.get_job(job_id)
    assembled = manager.load_result(job_id)
    opts = job.get("options") or {}
    req_fmt = (request.query_params.get("response_format") or opts.get("response_format") or "verbose_json").strip().lower()
    if req_fmt not in VALID_RESPONSE_FORMATS:
        raise InvalidRequestError(
            f"Unsupported response_format {req_fmt!r}; expected one of: json, verbose_json, text."
        )
    return _format_transcript_response(
        assembled,
        response_format=req_fmt,
        include_words=bool(opts.get("word_timestamps", False)) or bool(assembled.get("words")),
        include_segments=True,
    )


@router.delete("/v1/audio/transcription-jobs/{job_id}")
async def delete_transcription_job(job_id: str, request: Request) -> Response:
    manager: TranscriptionJobManager = request.app.state.transcription_jobs
    deleted, updated_view = await manager.cancel_or_delete(job_id)
    if deleted:
        return Response(status_code=204)
    return JSONResponse(updated_view, status_code=200)
