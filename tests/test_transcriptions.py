"""Tests for POST /v1/audio/transcriptions and /v1/audio/transcription-jobs."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi.testclient import TestClient

from gateway.engines.base import (
    EngineHealth,
    TranscriptSegment,
    TranscriptionChunk,
    TranscriptionEngine,
    TranscriptionRequest,
)
from gateway.engines.fakes import FakeTranscriptionEngine
from tests.conftest import build_app


def _sample_audio_bytes(seconds: int = 2) -> bytes:
    # 16 kHz mono 16-bit PCM silence (32000 bytes/sec).
    return b"\x00\x01" * (16000 * seconds)


class _GatedTranscriptionEngine(TranscriptionEngine):
    """Deterministic transcription engine that yields chunk 0, signals chunk 1 start, then waits or fails."""

    def __init__(self, *, fail_on_chunk_1: bool = False) -> None:
        self.fail_on_chunk_1 = fail_on_chunk_1
        self.chunk2_started = threading.Event()
        self.chunks_completed = 0
        self.cancelled_count = 0

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model="gated-stt-1")

    async def transcribe_chunks(self, request: TranscriptionRequest) -> AsyncIterator[TranscriptionChunk]:
        try:
            seg0 = TranscriptSegment(id=0, start_s=0.0, end_s=1.0, text="Chunk one", language="de", confidence=0.95)
            self.chunks_completed += 1
            yield TranscriptionChunk(
                chunk_index=0,
                total_chunks=5,
                audio_duration_s=5.0,
                segments=[seg0],
                language="de",
                model="gated-stt-1",
            )
            self.chunk2_started.set()
            if self.fail_on_chunk_1:
                raise RuntimeError("decoder failed on chunk 2")
            # Block until cancelled by DELETE, deadline, or shutdown.
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled_count += 1
            raise


def test_sync_transcription_formats_validation_and_extensions(tmp_path: Path) -> None:
    eng = FakeTranscriptionEngine(model_name="fake-stt-v1", num_chunks=2)
    app = build_app(tmp_path, engines={"transcription": eng})

    with TestClient(app) as client:
        # 1. verbose_json with diarize, word timestamps, candidate_languages, and phrase_list.
        r = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("meeting.wav", _sample_audio_bytes(2), "audio/wav")},
            data={
                "response_format": "verbose_json",
                "diarize": "true",
                "candidate_languages": json.dumps(["de-DE", "en-US"]),
                "phrase_list": json.dumps(["Bürgerversammlung", "Radweg"]),
                "timestamp_granularities[]": ["segment", "word"],
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["language"] == "de-DE"
        assert body["duration"] == 2.0
        assert "Bürgerversammlung" in body["text"]
        assert body["speakers"] == ["speaker_1", "speaker_2"]
        assert len(body["segments"]) == 2
        assert body["segments"][0]["speaker"] == "speaker_1"
        assert body["segments"][1]["speaker"] == "speaker_2"
        assert len(body["words"]) >= 4
        assert body["words"][0]["word"] == "Fake"

        # 2. json format.
        r_json = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", _sample_audio_bytes(1), "audio/wav")},
            data={"response_format": "json", "language": "en", "model": "whisper-1"},
        )
        assert r_json.status_code == 200
        assert set(r_json.json().keys()) == {"text"}
        assert r_json.json()["text"].startswith("Fake transcript")

        # 3. plain text format.
        r_txt = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", _sample_audio_bytes(1), "audio/wav")},
            data={"response_format": "text"},
        )
        assert r_txt.status_code == 200
        assert r_txt.headers["content-type"].startswith("text/plain")
        assert "Fake transcript" in r_txt.text

        # 4. Unknown form fields and incompatible options return 400.
        r_unk = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", _sample_audio_bytes(1), "audio/wav")},
            data={"unknown_audio_option": "whisper-1"},
        )
        assert r_unk.status_code == 400
        assert r_unk.json()["error"]["code"] == "unsupported_field"

        r_incompat = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", _sample_audio_bytes(1), "audio/wav")},
            data={"response_format": "json", "diarize": "true"},
        )
        assert r_incompat.status_code == 400
        assert r_incompat.json()["error"]["code"] == "incompatible_options"

    # Uploaded temporary files must all be removed.
    tmp_dir = tmp_path / "data" / "tmp"
    assert not tmp_dir.exists() or list(tmp_dir.iterdir()) == []
    # Call log must never record uploaded file names.
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert "meeting.wav" not in log_text
    assert "clip.wav" not in log_text


def test_sync_size_limit_and_deadline_remove_audio(tmp_path: Path) -> None:
    slow_eng = _GatedTranscriptionEngine()
    app = build_app(
        tmp_path,
        engines={"transcription": slow_eng},
        transcription_sync_max_bytes=1024,
        transcription_sync_deadline_s=0.15,
    )

    with TestClient(app) as client:
        # 1. Exceeding sync upload size limit (caught during streaming multipart parse) -> 413 directing to jobs API.
        r_big = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("huge.wav", b"\x00" * 2048, "audio/wav")},
        )
        assert r_big.status_code == 413
        assert r_big.json()["error"]["code"] == "audio_too_large"
        assert "transcription-jobs" in r_big.json()["error"]["message"]

        # 2. Oversize Content-Length rejected immediately before parsing.
        r_cl = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("huge2.wav", b"\x00" * (300 * 1024), "audio/wav")},
        )
        assert r_cl.status_code == 413
        assert r_cl.json()["error"]["code"] == "audio_too_large"

        # 3. Exceeding sync deadline -> 504 mentioning jobs endpoint, engine observes cancellation.
        r_slow = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("small.wav", b"\x00" * 512, "audio/wav")},
        )
        assert r_slow.status_code == 504
        assert r_slow.json()["error"]["code"] == "deadline_exceeded"
        assert "transcription-jobs" in r_slow.json()["error"]["message"]
        assert slow_eng.cancelled_count == 1

    tmp_dir = tmp_path / "data" / "tmp"
    assert not tmp_dir.exists() or list(tmp_dir.iterdir()) == []


def test_transcription_job_lifecycle_and_audio_cleanup(tmp_path: Path) -> None:
    eng = FakeTranscriptionEngine(num_chunks=3, chunk_delay_s=0.0)
    app = build_app(tmp_path, engines={"transcription": eng}, transcription_job_max_bytes=200_000)

    with TestClient(app) as client:
        # Oversize and empty job uploads must be rejected without leaving orphan job dirs.
        r_oversize = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("too_big.wav", b"\x00" * 210_000, "audio/wav")},
        )
        assert r_oversize.status_code == 413
        r_empty = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert r_empty.status_code == 400
        jobs_root = tmp_path / "data" / "transcription_jobs"
        assert not jobs_root.exists() or list(jobs_root.iterdir()) == []

        r_create = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("session.wav", _sample_audio_bytes(2), "audio/wav")},
            data={
                "diarize": "true",
                "candidate_languages": "de-DE,en-US",
                "phrase_list": "Haushaltsplan",
                "timestamp_granularities[]": "word",
            },
        )
        assert r_create.status_code == 201
        job = r_create.json()
        job_id = job["id"]
        assert r_create.headers["location"] == f"/v1/audio/transcription-jobs/{job_id}"
        assert job["status"] in ("queued", "running", "succeeded")

        # Poll until succeeded (zero-delay fake finishes within milliseconds).
        status_body = job
        for _ in range(200):
            r_poll = client.get(f"/v1/audio/transcription-jobs/{job_id}")
            assert r_poll.status_code == 200
            status_body = r_poll.json()
            if status_body["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(0.01)

        assert status_body["status"] == "succeeded"
        assert status_body["progress"] == 1.0
        assert status_body["chunks_completed"] == 3

        # Uploaded audio must have been removed upon completion.
        job_dir = jobs_root / job_id
        assert not (job_dir / "audio.bin").exists()

        # Fetch result.
        r_res = client.get(f"/v1/audio/transcription-jobs/{job_id}/result")
        assert r_res.status_code == 200
        res = r_res.json()
        assert "Haushaltsplan" in res["text"]
        assert len(res["segments"]) == 3
        assert len(res["words"]) >= 3

        # Deleting a finished job removes its directory and returns 204.
        r_del = client.delete(f"/v1/audio/transcription-jobs/{job_id}")
        assert r_del.status_code == 204
        assert not job_dir.exists()
        assert client.get(f"/v1/audio/transcription-jobs/{job_id}").status_code == 404


def test_job_cancellation_stops_work_between_chunks(tmp_path: Path) -> None:
    eng = _GatedTranscriptionEngine()
    app = build_app(tmp_path, engines={"transcription": eng})

    with TestClient(app) as client:
        r_create = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("long.wav", _sample_audio_bytes(2), "audio/wav")},
        )
        assert r_create.status_code == 201
        job_id = r_create.json()["id"]

        # Deterministic wait: chunk 0 has completed and chunk 1 is blocked awaiting cancellation.
        assert eng.chunk2_started.wait(timeout=5.0)
        st = client.get(f"/v1/audio/transcription-jobs/{job_id}").json()
        assert st["status"] == "running"
        assert st["chunks_completed"] == 1

        r_cancel = client.delete(f"/v1/audio/transcription-jobs/{job_id}")
        assert r_cancel.status_code == 200
        assert r_cancel.json()["status"] == "cancelled"
        assert eng.chunks_completed == 1
        assert eng.cancelled_count == 1

        # Audio deleted, no result file written, result endpoint returns 409.
        job_dir = tmp_path / "data" / "transcription_jobs" / job_id
        assert not (job_dir / "audio.bin").exists()
        assert not (job_dir / "result.json").exists()
        assert client.get(f"/v1/audio/transcription-jobs/{job_id}/result").status_code == 409


def test_job_failure_deadline_and_graceful_shutdown_logging(tmp_path: Path) -> None:
    # 1. Engine exception transitions job to failed and removes uploaded audio.
    fail_eng = _GatedTranscriptionEngine(fail_on_chunk_1=True)
    app_fail = build_app(tmp_path / "fail", engines={"transcription": fail_eng})
    with TestClient(app_fail) as client:
        job_id = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("a.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]
        assert fail_eng.chunk2_started.wait(timeout=5.0)
        st = {}
        for _ in range(200):
            st = client.get(f"/v1/audio/transcription-jobs/{job_id}").json()
            if st["status"] == "failed":
                break
            time.sleep(0.01)
        assert st["status"] == "failed"
        assert st["error"]["code"] == "engine_error"
        assert not (tmp_path / "fail" / "data" / "transcription_jobs" / job_id / "audio.bin").exists()
        assert client.get(f"/v1/audio/transcription-jobs/{job_id}/result").status_code == 409

    # 2. Job deadline transitions job to failed with deadline_exceeded and cancels engine.
    slow_eng = _GatedTranscriptionEngine()
    app_to = build_app(tmp_path / "timeout", engines={"transcription": slow_eng}, transcription_job_deadline_s=0.15)
    with TestClient(app_to) as client:
        job_id = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("b.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]
        assert slow_eng.chunk2_started.wait(timeout=5.0)
        st = {}
        for _ in range(200):
            st = client.get(f"/v1/audio/transcription-jobs/{job_id}").json()
            if st["status"] == "failed":
                break
            time.sleep(0.01)
        assert st["status"] == "failed"
        assert st["error"]["code"] == "deadline_exceeded"
        assert slow_eng.cancelled_count == 1
        assert not (tmp_path / "timeout" / "data" / "transcription_jobs" / job_id / "audio.bin").exists()

    # 3. Graceful shutdown while a job is running deletes audio and logs shutdown (not ok/200).
    shut_eng = _GatedTranscriptionEngine()
    app_shut = build_app(tmp_path / "shut", engines={"transcription": shut_eng})
    with TestClient(app_shut) as client:
        job_id = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("c.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]
        assert shut_eng.chunk2_started.wait(timeout=5.0)

    job_dir = tmp_path / "shut" / "data" / "transcription_jobs" / job_id
    assert not (job_dir / "audio.bin").exists()
    persisted = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "failed"
    assert persisted["error"]["code"] == "interrupted_by_shutdown"

    log_records = [
        json.loads(line)
        for line in (tmp_path / "shut" / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    worker_logs = [r for r in log_records if r.get("error_code") == "shutdown"]
    assert len(worker_logs) == 1
    assert worker_logs[0]["outcome"] == "cancelled"
    assert worker_logs[0]["status_code"] == 499


def test_restart_sweeps_temp_audio_orphans_and_marks_inflight_jobs_failed(tmp_path: Path) -> None:
    tmp_dir = tmp_path / "data" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stray_sync = tmp_dir / "sync_crashed_1234.bin"
    stray_sync.write_bytes(b"leftover-sync-audio")

    jobs_root = tmp_path / "data" / "transcription_jobs"
    running_dir = jobs_root / "job-running-1"
    queued_dir = jobs_root / "job-queued-2"
    done_dir = jobs_root / "job-done-3"
    orphan_dir = jobs_root / "orphan-no-meta"
    for d in (running_dir, queued_dir, done_dir, orphan_dir):
        d.mkdir(parents=True, exist_ok=True)

    (orphan_dir / "audio.bin").write_bytes(b"orphan-audio")
    (running_dir / "audio.bin").write_bytes(b"raw-audio-1")
    (running_dir / "job.json").write_text(
        json.dumps(
            {
                "id": "job-running-1",
                "status": "running",
                "created_at": "2026-11-29T10:00:00Z",
                "updated_at": "2026-11-29T10:01:00Z",
                "started_at": "2026-11-29T10:00:05Z",
                "finished_at": None,
                "progress": 0.4,
                "chunks_completed": 2,
                "error": None,
                "options": {},
            }
        ),
        encoding="utf-8",
    )
    (queued_dir / "audio.bin").write_bytes(b"raw-audio-2")
    (queued_dir / "job.json").write_text(
        json.dumps(
            {
                "id": "job-queued-2",
                "status": "queued",
                "created_at": "2026-11-29T10:00:00Z",
                "updated_at": "2026-11-29T10:00:00Z",
                "started_at": None,
                "finished_at": None,
                "progress": 0.0,
                "chunks_completed": 0,
                "error": None,
                "options": {},
            }
        ),
        encoding="utf-8",
    )
    (done_dir / "job.json").write_text(
        json.dumps(
            {
                "id": "job-done-3",
                "status": "succeeded",
                "created_at": "2026-11-29T09:00:00Z",
                "updated_at": "2026-11-29T09:02:00Z",
                "started_at": "2026-11-29T09:00:01Z",
                "finished_at": "2026-11-29T09:02:00Z",
                "progress": 1.0,
                "chunks_completed": 1,
                "error": None,
                "options": {"response_format": "json"},
            }
        ),
        encoding="utf-8",
    )
    (done_dir / "result.json").write_text(
        json.dumps({"task": "transcribe", "text": "Finished earlier", "language": "de", "duration": 1.0, "segments": [], "words": [], "speakers": []}),
        encoding="utf-8",
    )

    app = build_app(tmp_path, engines={"transcription": FakeTranscriptionEngine()})
    with TestClient(app) as client:
        assert not stray_sync.exists()
        assert not orphan_dir.exists()

        r1 = client.get("/v1/audio/transcription-jobs/job-running-1")
        assert r1.status_code == 200
        j1 = r1.json()
        assert j1["status"] == "failed"
        assert j1["error"]["code"] == "interrupted_by_restart"
        assert "restart" in j1["error"]["message"].lower()
        assert not (running_dir / "audio.bin").exists()

        r2 = client.get("/v1/audio/transcription-jobs/job-queued-2")
        assert r2.status_code == 200
        assert r2.json()["status"] == "failed"
        assert r2.json()["error"]["code"] == "interrupted_by_restart"
        assert not (queued_dir / "audio.bin").exists()

        r3 = client.get("/v1/audio/transcription-jobs/job-done-3/result")
        assert r3.status_code == 200
        assert r3.json() == {"text": "Finished earlier"}


def test_transcription_503_before_warmup(tmp_path: Path) -> None:
    app = build_app(
        tmp_path,
        engines={"transcription": FakeTranscriptionEngine()},
        warm_on_startup=False,
        retry_after_s=9,
        transcription_job_max_bytes=64,
    )
    with TestClient(app) as client:
        r_sync = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", b"\x00\x01" * 100, "audio/wav")},
        )
        assert r_sync.status_code == 503
        assert r_sync.headers["retry-after"] == "9"

        # Readiness is checked before accepting an oversized job upload.
        r_job = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("a.wav", b"\x00\x01" * 100, "audio/wav")},
        )
        assert r_job.status_code == 503
        assert r_job.headers["retry-after"] == "9"


def test_job_engine_cancelled_error_fails_job_without_killing_worker(tmp_path: Path) -> None:
    """An engine-raised CancelledError must mark the job failed/engine_error and keep the worker alive."""
    class _CancelOnceEngine(TranscriptionEngine):
        def __init__(self) -> None:
            self.calls = 0
            self.job1_entered = threading.Event()
            self._loop: asyncio.AbstractEventLoop | None = None
            self._release: asyncio.Event | None = None

        @property
        def engine_label(self) -> str:
            return "fake engine"

        @property
        def is_fake(self) -> bool:
            return True

        async def warm(self, timeout_s: float) -> None:
            return None

        async def health(self, timeout_s: float) -> EngineHealth:
            return EngineHealth(healthy=True, model="cancel-once-1")

        def release_job1(self) -> None:
            if self._loop is not None and self._release is not None:
                self._loop.call_soon_threadsafe(self._release.set)

        async def transcribe_chunks(self, request: TranscriptionRequest) -> AsyncIterator[TranscriptionChunk]:
            self.calls += 1
            if self.calls == 1:
                self._loop = asyncio.get_running_loop()
                self._release = asyncio.Event()
                self.job1_entered.set()
                await self._release.wait()
                raise asyncio.CancelledError("engine internal task cancelled")
            yield TranscriptionChunk(
                chunk_index=0,
                total_chunks=1,
                audio_duration_s=1.0,
                segments=[TranscriptSegment(id=0, start_s=0.0, end_s=1.0, text="Second job ok", language="en")],
                language="en",
                model="cancel-once-1",
            )

    eng = _CancelOnceEngine()
    app = build_app(tmp_path, engines={"transcription": eng})
    with TestClient(app) as client:
        j1 = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("j1.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]
        assert eng.job1_entered.wait(timeout=2.0)

        # Queue job 2 BEFORE releasing job 1 so job 2 depends on the existing worker surviving.
        j2 = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("j2.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]
        eng.release_job1()

        st1 = {}
        for _ in range(40):
            st1 = client.get(f"/v1/audio/transcription-jobs/{j1}").json()
            if st1["status"] in ("failed", "cancelled", "succeeded"):
                break
            time.sleep(0.01)
        assert st1["status"] == "failed", f"Job 1 should be failed, got {st1}"
        assert st1["error"]["code"] == "engine_error"

        st2 = {}
        for _ in range(40):
            st2 = client.get(f"/v1/audio/transcription-jobs/{j2}").json()
            if st2["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(0.01)
        assert st2["status"] == "succeeded", f"Queued job 2 never completed; worker died: {st2}"

    logs = [
        json.loads(line)
        for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    worker_err_logs = [r for r in logs if r.get("job") == "transcription_job" and r.get("error_code") == "engine_error"]
    assert len(worker_err_logs) == 1
    assert worker_err_logs[0]["outcome"] == "error"


def test_job_cancellation_honours_cleanup_grace_and_removes_audio(tmp_path: Path) -> None:
    """Cancelling a running job must give engine cleanup its grace period, prevent overlap, and delete audio.bin."""
    class _SlowCleanupEngine(TranscriptionEngine):
        def __init__(self) -> None:
            self.calls = 0
            self.chunk2_started = threading.Event()
            self.cleanup_finished = False
            self.overlap_detected = False

        @property
        def engine_label(self) -> str:
            return "fake engine"

        @property
        def is_fake(self) -> bool:
            return True

        async def warm(self, timeout_s: float) -> None:
            return None

        async def health(self, timeout_s: float) -> EngineHealth:
            return EngineHealth(healthy=True, model="slow-cleanup-1")

        async def transcribe_chunks(self, request: TranscriptionRequest) -> AsyncIterator[TranscriptionChunk]:
            self.calls += 1
            if self.calls == 1:
                fh = open(request.audio_path, "rb")
                try:
                    yield TranscriptionChunk(
                        chunk_index=0,
                        total_chunks=3,
                        audio_duration_s=3.0,
                        segments=[TranscriptSegment(id=0, start_s=0.0, end_s=1.0, text="First", language="en")],
                        language="en",
                        model="slow-cleanup-1",
                    )
                    self.chunk2_started.set()
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    # Simulate 150 ms async teardown while still holding audio.bin open (exceeds old 50 ms step).
                    await asyncio.sleep(0.15)
                    self.cleanup_finished = True
                    raise
                finally:
                    fh.close()
            else:
                if not self.cleanup_finished:
                    self.overlap_detected = True
                yield TranscriptionChunk(
                    chunk_index=0,
                    total_chunks=1,
                    audio_duration_s=1.0,
                    segments=[TranscriptSegment(id=0, start_s=0.0, end_s=1.0, text="Second", language="en")],
                    language="en",
                    model="slow-cleanup-1",
                )

    eng = _SlowCleanupEngine()
    app = build_app(tmp_path, engines={"transcription": eng})
    with TestClient(app) as client:
        j1 = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("j1.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]
        assert eng.chunk2_started.wait(timeout=2.0)

        j2 = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("j2.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]

        r_del = client.delete(f"/v1/audio/transcription-jobs/{j1}")
        assert r_del.status_code == 200
        assert r_del.json()["status"] == "cancelled"

        st2 = {}
        for _ in range(100):
            st2 = client.get(f"/v1/audio/transcription-jobs/{j2}").json()
            if st2["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(0.01)

        assert eng.cleanup_finished is True
        assert eng.overlap_detected is False
        assert not (tmp_path / "data" / "transcription_jobs" / j1 / "audio.bin").exists()
        assert st2["status"] == "succeeded"


def test_malformed_multipart_body_returns_400(tmp_path: Path) -> None:
    """Malformed multipart/form-data bodies must return HTTP 400 instead of 500."""
    app = build_app(tmp_path, engines={"transcription": FakeTranscriptionEngine()})
    bad_body = b"--abc\r\nBadHeaderNoColon\r\n\r\ndata\r\n--abc--\r\n"
    headers = {"Content-Type": "multipart/form-data; boundary=abc"}

    with TestClient(app, raise_server_exceptions=False) as client:
        r_sync = client.post("/v1/audio/transcriptions", content=bad_body, headers=headers)
        assert r_sync.status_code == 400
        r_job = client.post("/v1/audio/transcription-jobs", content=bad_body, headers=headers)
        assert r_job.status_code == 400


def test_transcription_strict_form_validation_and_many_phrase_fields(tmp_path: Path) -> None:
    """Repeated file, file in text field, speaker bounds without diarize, invalid display_name, and >64 phrase_list fields."""
    eng = FakeTranscriptionEngine()
    app = build_app(tmp_path, engines={"transcription": eng})
    sample = _sample_audio_bytes(1)

    with TestClient(app) as client:
        # 1. Repeated 'file' part rejected with 400.
        r_dup_file = client.post(
            "/v1/audio/transcriptions",
            files=[
                ("file", ("a.wav", sample, "audio/wav")),
                ("file", ("b.wav", sample, "audio/wav")),
            ],
        )
        assert r_dup_file.status_code == 400
        assert r_dup_file.json()["error"]["code"] == "duplicate_field"

        # 2. File part sent under a text field name rejected with 400.
        r_file_in_text = client.post(
            "/v1/audio/transcriptions",
            files=[
                ("file", ("a.wav", sample, "audio/wav")),
                ("language", ("lang.txt", b"en", "text/plain")),
            ],
        )
        assert r_file_in_text.status_code == 400

        # 3. min_speakers / max_speakers without diarize=true rejected with 400.
        r_min_nodiar = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", sample, "audio/wav")},
            data={"response_format": "verbose_json", "min_speakers": "2"},
        )
        assert r_min_nodiar.status_code == 400
        assert r_min_nodiar.json()["error"]["code"] == "incompatible_options"

        r_max_nodiar = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("a.wav", sample, "audio/wav")},
            data={"max_speakers": "4"},
        )
        assert r_max_nodiar.status_code == 400
        assert r_max_nodiar.json()["error"]["code"] == "incompatible_options"

        # 4. display_name on sync route rejected with 400.
        r_sync_name = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", sample, "audio/wav")},
            data={"display_name": "council"},
        )
        assert r_sync_name.status_code == 400
        assert r_sync_name.json()["error"]["code"] == "unsupported_field"

        # 5. Over-long display_name (>120 chars) on job route rejected with 400 (never silently truncated).
        r_long_name = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("a.wav", sample, "audio/wav")},
            data={"display_name": "x" * 121},
        )
        assert r_long_name.status_code == 400

        # 6. Repeated single text field rejected with 400 duplicate_field.
        r_dup_lang = client.post(
            "/v1/audio/transcriptions",
            files=[
                ("file", ("a.wav", sample, "audio/wav")),
                ("language", (None, "de")),
                ("language", (None, "en")),
            ],
        )
        assert r_dup_lang.status_code == 400
        assert r_dup_lang.json()["error"]["code"] == "duplicate_field"

        # 7. More than 64 repeated phrase_list fields (documented up to 500) succeed and merge cleanly.
        phrases = [f"term_{i}" for i in range(70)]
        r_many = client.post(
            "/v1/audio/transcriptions",
            files=[("file", ("a.wav", sample, "audio/wav"))]
            + [("phrase_list", (None, p)) for p in phrases]
            + [("candidate_languages", (None, "de")), ("candidate_languages", (None, "en"))],
        )
        assert r_many.status_code == 200
        assert eng.last_request is not None
        assert len(eng.last_request.phrase_list) == 70
        assert eng.last_request.candidate_languages == ["de", "en"]


def test_sync_engine_error_queued_cancel_and_queued_shutdown(tmp_path: Path) -> None:
    """Sync engine error returns 502; queued jobs cancel cleanly and are cleaned up on shutdown."""
    # 1. Sync engine error returns 502 and deletes temp audio.
    fail_eng = _GatedTranscriptionEngine(fail_on_chunk_1=True)
    app_sync_err = build_app(tmp_path / "sync_err", engines={"transcription": fail_eng})
    with TestClient(app_sync_err) as client:
        r_err = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("err.wav", _sample_audio_bytes(1), "audio/wav")},
        )
        assert r_err.status_code == 502
        assert r_err.json()["error"]["code"] == "engine_error"
    tmp_dir = tmp_path / "sync_err" / "data" / "tmp"
    assert not tmp_dir.exists() or list(tmp_dir.iterdir()) == []

    # 2. Cancelling a queued job while job 1 is running removes its audio and skips running it.
    eng_q = _GatedTranscriptionEngine()
    app_q = build_app(tmp_path / "queued", engines={"transcription": eng_q})
    with TestClient(app_q) as client:
        j1 = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("j1.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]
        assert eng_q.chunk2_started.wait(timeout=2.0)

        r_j2 = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("j2.wav", _sample_audio_bytes(1), "audio/wav")},
        )
        assert r_j2.status_code == 201
        assert r_j2.json()["status"] == "queued"
        j2 = r_j2.json()["id"]

        r_cancel_q = client.delete(f"/v1/audio/transcription-jobs/{j2}")
        assert r_cancel_q.status_code == 200
        assert r_cancel_q.json()["status"] == "cancelled"
        assert not (tmp_path / "queued" / "data" / "transcription_jobs" / j2 / "audio.bin").exists()

        # Queue a third job and let graceful shutdown clean it up while still queued.
        j3 = client.post(
            "/v1/audio/transcription-jobs",
            files={"file": ("j3.wav", _sample_audio_bytes(1), "audio/wav")},
        ).json()["id"]

    j3_dir = tmp_path / "queued" / "data" / "transcription_jobs" / j3
    assert not (j3_dir / "audio.bin").exists()
    j3_meta = json.loads((j3_dir / "job.json").read_text(encoding="utf-8"))
    assert j3_meta["status"] == "failed"
    assert j3_meta["error"]["code"] == "interrupted_by_shutdown"
