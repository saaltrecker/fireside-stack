"""Tests for live speech WebSocket endpoint GET /v1/realtime/transcription."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from gateway.engines.base import (
    EngineHealth,
    RealtimeEvent,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeTranscriptionEngine,
)
from gateway.engines.fakes import FakeRealtimeTranscriptionEngine, _FakeRealtimeSession
from tests.conftest import build_app, ws_expect_close, ws_receive_json


class _GatedRealtimeSession(_FakeRealtimeSession):
    """Deterministic session that blocks on the first push_audio call until released or fails on command."""

    def __init__(
        self,
        config: RealtimeSessionConfig,
        *,
        utterance_bytes: int,
        gate_event: threading.Event,
        fail_on_push: bool = False,
    ) -> None:
        super().__init__(config, utterance_bytes=utterance_bytes, frame_delay_s=0.0)
        self._gate_event = gate_event
        self._fail_on_push = fail_on_push
        self._loop: asyncio.AbstractEventLoop | None = None
        self._release: asyncio.Event | None = None
        self._blocked_once = False
        self.pushed_count = 0

    def release(self) -> None:
        if self._loop is not None and self._release is not None:
            self._loop.call_soon_threadsafe(self._release.set)

    async def push_audio(self, pcm_bytes: bytes) -> None:
        if self._fail_on_push:
            raise RuntimeError("asr engine crashed")
        if not self._blocked_once:
            self._blocked_once = True
            self._loop = asyncio.get_running_loop()
            self._release = asyncio.Event()
            self._gate_event.set()
            await self._release.wait()
        self.pushed_count += 1
        await super().push_audio(pcm_bytes)


class _GatedRealtimeEngine(RealtimeTranscriptionEngine):
    def __init__(self, *, utterance_bytes: int = 640, fail_on_push: bool = False) -> None:
        self._utterance_bytes = utterance_bytes
        self._fail_on_push = fail_on_push
        self.first_frame_entered = threading.Event()
        self.last_session: _GatedRealtimeSession | None = None

    @property
    def engine_label(self) -> str:
        return "fake engine"

    @property
    def is_fake(self) -> bool:
        return True

    async def warm(self, timeout_s: float) -> None:
        return None

    async def health(self, timeout_s: float) -> EngineHealth:
        return EngineHealth(healthy=True, model="gated-rt-1")

    async def open_session(self, config: RealtimeSessionConfig) -> RealtimeSession:
        self.first_frame_entered.clear()
        sess = _GatedRealtimeSession(
            config,
            utterance_bytes=self._utterance_bytes,
            gate_event=self.first_frame_entered,
            fail_on_push=self._fail_on_push,
        )
        self.last_session = sess
        return sess

    def release(self) -> None:
        if self.last_session is not None:
            self.last_session.release()


def test_realtime_exact_event_order_with_revision_speaker_update_and_mid_session_update(tmp_path: Path) -> None:
    eng = FakeRealtimeTranscriptionEngine(utterance_bytes=16000)
    app = build_app(tmp_path, engines={"realtime_transcription": eng})

    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json(
                {
                    "type": "session.update",
                    "session": {
                        "sample_rate": 16000,
                        "channels": 1,
                        "encoding": "pcm_s16le",
                        "candidate_languages": ["de-DE", "en-US"],
                        "phrase_list": ["Bürgerversammlung"],
                        "diarization": True,
                        "second_pass": True,
                    },
                }
            )
            e1 = ws_receive_json(ws)
            assert e1["type"] == "session.ready"
            assert e1["session"]["sample_rate"] == 16000
            assert e1["session"]["candidate_languages"] == ["de-DE", "en-US"]
            assert e1["session"]["phrase_list"] == ["Bürgerversammlung"]

            # Frame 1: 8192 bytes (256 ms) -> partial with speaker "unknown".
            ws.send_bytes(b"\x00\x01" * 4096)
            e2 = ws_receive_json(ws)
            assert e2["type"] == "transcript.partial"
            assert e2["utterance_id"] == "utt_1"
            assert e2["speaker"] == "unknown"
            assert e2["start_ms"] == 0
            assert e2["duration_ms"] == 256

            # Frame 2: 8192 bytes -> crosses 16000-byte threshold -> partial, final, revised, speaker.updated.
            ws.send_bytes(b"\x00\x01" * 4096)
            e3 = ws_receive_json(ws)
            e4 = ws_receive_json(ws)
            e5 = ws_receive_json(ws)
            e6 = ws_receive_json(ws)

            assert [e3["type"], e4["type"], e5["type"], e6["type"]] == [
                "transcript.partial",
                "transcript.final",
                "transcript.revised",
                "speaker.updated",
            ]
            assert e3["speaker"] == "provisional_1"
            assert e4["utterance_id"] == "utt_1"
            assert e4["start_ms"] == 0
            assert e4["duration_ms"] == 512
            assert e4["language"] == "de-DE"
            assert e4["confidence"] == 0.91
            assert e4["speaker"] == "provisional_1"
            assert "Bürgerversammlung" in e4["text"]
            assert len(e4["words"]) == 3

            assert e5["utterance_id"] == "utt_1"
            assert e5["text"] == e4["text"] + "."
            assert e5["confidence"] == 0.96
            assert e5["words"][-1]["word"].endswith(".")
            assert e5["words"][0]["confidence"] == 0.96

            assert e6["action"] == "stabilized"
            assert e6["previous_speaker"] == "provisional_1"
            assert e6["speaker"] == "speaker_1"
            assert e6["utterance_ids"] == ["utt_1"]

            # Mid-session config change: switch language and phrase list.
            ws.send_json(
                {
                    "type": "session.update",
                    "session": {
                        "candidate_languages": ["en-US"],
                        "phrase_list": ["TownHall"],
                    },
                }
            )
            e7 = ws_receive_json(ws)
            assert e7["type"] == "session.ready"
            assert e7["updated"] is True
            assert e7["session"]["candidate_languages"] == ["en-US"]
            assert e7["session"]["phrase_list"] == ["TownHall"]

            # Frame 3: 4096 bytes (128 ms, below utterance threshold) + clean stop flushes utt_2.
            ws.send_bytes(b"\x00\x02" * 2048)
            ws.send_json({"type": "session.stop"})

            tail_events = []
            while True:
                evt = ws_receive_json(ws)
                tail_events.append(evt)
                if evt["type"] == "session.closed":
                    break
            assert ws_expect_close(ws) == 1000

            assert [e["type"] for e in tail_events] == [
                "transcript.partial",
                "transcript.final",
                "transcript.revised",
                "speaker.updated",
                "session.closed",
            ]
            utt2_final = tail_events[1]
            assert utt2_final["utterance_id"] == "utt_2"
            assert utt2_final["language"] == "en-US"
            assert "TownHall" in utt2_final["text"]
            assert utt2_final["start_ms"] == 512
            assert utt2_final["duration_ms"] == 128

            closed = tail_events[-1]
            assert closed["reason"] == "client_stop"
            assert closed["audio_bytes"] == 20480
            assert closed["audio_ms"] == 640
            assert closed["dropped_frames"] == 0
            assert closed["dropped_bytes"] == 0
            assert closed["dropped_ms"] == 0


def test_realtime_rejects_audio_before_init_bad_config_and_container_headers(tmp_path: Path) -> None:
    app = build_app(tmp_path, engines={"realtime_transcription": FakeRealtimeTranscriptionEngine()})

    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_bytes(b"\x00\x01" * 16)
            err1 = ws_receive_json(ws)
            assert err1["type"] == "session.error"
            assert err1["error"]["code"] == "session_not_initialized"
            assert err1["error"]["recoverable"] is True

            # Unknown session key and float sample_rate must be rejected.
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000, "extra_key": True}})
            err_extra = ws_receive_json(ws)
            assert err_extra["error"]["code"] == "invalid_session_config"

            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000.0}})
            err_float = ws_receive_json(ws)
            assert err_float["error"]["code"] == "invalid_session_config"

            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"

            # WAV container header is non-recoverable and closes the session with code 1003.
            ws.send_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            err2 = ws_receive_json(ws)
            assert err2["type"] == "session.error"
            assert err2["error"]["code"] == "invalid_audio_format"
            assert err2["error"]["recoverable"] is False
            closed = ws_receive_json(ws)
            assert closed["type"] == "session.closed"
            assert closed["reason"] == "invalid_audio_format"
            assert ws_expect_close(ws) == 1003

        # MP4/M4A ftyp box header is also rejected with close code 1003.
        with client.websocket_connect("/v1/realtime/transcription") as ws_mp4:
            ws_mp4.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws_mp4)["type"] == "session.ready"
            ws_mp4.send_bytes(b"\x00\x00\x00\x18ftypisom")
            err_mp4 = ws_receive_json(ws_mp4)
            assert err_mp4["error"]["code"] == "invalid_audio_format"
            assert err_mp4["error"]["recoverable"] is False
            assert ws_receive_json(ws_mp4)["type"] == "session.closed"
            assert ws_expect_close(ws_mp4) == 1003

        # Clean session.stop before init closes with code 1000.
        with client.websocket_connect("/v1/realtime/transcription") as ws_early:
            ws_early.send_json({"type": "session.stop"})
            cls_early = ws_receive_json(ws_early)
            assert cls_early["type"] == "session.closed"
            assert cls_early["reason"] == "client_stop"
            assert ws_expect_close(ws_early) == 1000


def test_realtime_max_parallel_sessions_refusal_and_disconnect_release(tmp_path: Path) -> None:
    app = build_app(
        tmp_path,
        engines={"realtime_transcription": FakeRealtimeTranscriptionEngine()},
        realtime_max_sessions=1,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws1:
            ws1.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws1)["type"] == "session.ready"

            # Second parallel session exceeds limit of 1 -> clear error + closed + 1013.
            with client.websocket_connect("/v1/realtime/transcription") as ws2:
                e_err = ws_receive_json(ws2)
                e_cls = ws_receive_json(ws2)
                assert e_err["type"] == "session.error"
                assert e_err["error"]["code"] == "max_sessions_exceeded"
                assert e_err["error"]["recoverable"] is False
                assert e_cls["type"] == "session.closed"
                assert e_cls["reason"] == "capacity_exceeded"
                assert ws_expect_close(ws2) == 1013

        # After ws1 disconnects, the slot is released and a new session succeeds.
        with client.websocket_connect("/v1/realtime/transcription") as ws3:
            ws3.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws3)["type"] == "session.ready"
            ws3.send_json({"type": "session.stop"})
            assert ws_receive_json(ws3)["type"] == "session.closed"
            assert ws_expect_close(ws3) == 1000


def test_realtime_backpressure_drop_oldest_close_and_clean_stop_on_full_queue(tmp_path: Path) -> None:
    frame_20ms = b"\x00\x01" * 320  # 640 bytes = 20 ms at 16 kHz mono s16le

    # 1. drop_oldest policy (deterministic gate): evicts Frame 2, reports dropped_bytes/ms, advances timeline.
    eng_drop = _GatedRealtimeEngine(utterance_bytes=640)
    app_drop = build_app(
        tmp_path / "drop",
        engines={"realtime_transcription": eng_drop},
        realtime_max_queue_frames=2,
        realtime_backpressure_policy="drop_oldest",
    )
    with TestClient(app_drop) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
            try:
                ws.send_bytes(frame_20ms)  # Frame 1 -> held by feeder
                assert eng_drop.first_frame_entered.wait(timeout=5.0)
                ws.send_bytes(frame_20ms)  # Frame 2 -> queue 1/2
                ws.send_bytes(frame_20ms)  # Frame 3 -> queue 2/2 (full)
                ws.send_bytes(frame_20ms)  # Frame 4 -> evicts Frame 2 (640 B / 20 ms)

                bp_evt = ws_receive_json(ws)
                assert bp_evt["type"] == "session.error"
                assert bp_evt["error"]["code"] == "backpressure_dropped"
                assert bp_evt["error"]["recoverable"] is True
                assert bp_evt["error"]["dropped_frames"] == 1
                assert bp_evt["error"]["dropped_bytes"] == 640
                assert bp_evt["error"]["dropped_ms"] == 20
            finally:
                eng_drop.release()

            ws.send_json({"type": "session.stop"})
            events = []
            while True:
                evt = ws_receive_json(ws)
                events.append(evt)
                if evt["type"] == "session.closed":
                    break
            assert ws_expect_close(ws) == 1000
            finals = [e for e in events if e["type"] == "transcript.final"]
            assert len(finals) == 3
            assert finals[0]["start_ms"] == 0
            # Frame 2 (20 ms) was dropped and accounted for via skip_audio(640), so utt_2 starts at 40 ms.
            assert finals[1]["start_ms"] == 40
            assert finals[2]["start_ms"] == 60
            closed = events[-1]
            assert closed["dropped_frames"] == 1
            assert closed["dropped_bytes"] == 640
            assert closed["dropped_ms"] == 20

    # 2. close policy (deterministic gate): 4th frame overflows queue -> non-recoverable error + close 1013.
    eng_close = _GatedRealtimeEngine(utterance_bytes=200_000)
    app_close = build_app(
        tmp_path / "close",
        engines={"realtime_transcription": eng_close},
        realtime_max_queue_frames=2,
        realtime_backpressure_policy="close",
    )
    with TestClient(app_close) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
            try:
                ws.send_bytes(frame_20ms)  # Frame 1 -> held by feeder
                assert eng_close.first_frame_entered.wait(timeout=5.0)
                ws.send_bytes(frame_20ms)  # Frame 2 -> queue 1/2
                ws.send_bytes(frame_20ms)  # Frame 3 -> queue 2/2
                ws.send_bytes(frame_20ms)  # Frame 4 -> overflow

                err_evt = ws_receive_json(ws)
                cls_evt = ws_receive_json(ws)
                assert err_evt["type"] == "session.error"
                assert err_evt["error"]["code"] == "backpressure_overflow"
                assert err_evt["error"]["recoverable"] is False
                assert cls_evt["type"] == "session.closed"
                assert cls_evt["reason"] == "backpressure_overflow"
                assert ws_expect_close(ws) == 1013
            finally:
                eng_close.release()

    # 3. Clean session.stop on a full queue waits for capacity instead of evicting queued frames.
    eng_stop = _GatedRealtimeEngine(utterance_bytes=200_000)
    app_stop = build_app(
        tmp_path / "stop_full",
        engines={"realtime_transcription": eng_stop},
        realtime_max_queue_frames=2,
        realtime_backpressure_policy="close",
    )
    with TestClient(app_stop) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
            try:
                ws.send_bytes(frame_20ms)
                assert eng_stop.first_frame_entered.wait(timeout=5.0)
                ws.send_bytes(frame_20ms)
                ws.send_bytes(frame_20ms)
                ws.send_json({"type": "session.stop"})
                time.sleep(0.03)
            finally:
                eng_stop.release()

            tail = []
            while True:
                evt = ws_receive_json(ws)
                tail.append(evt)
                if evt["type"] == "session.closed":
                    break
            assert ws_expect_close(ws) == 1000
            assert tail[-1]["reason"] == "client_stop"
            assert tail[-1]["dropped_frames"] == 0
            assert tail[-1]["audio_bytes"] == 3 * len(frame_20ms)
            assert eng_stop.last_session is not None
            assert eng_stop.last_session.pushed_count == 3


def test_realtime_engine_error_init_timeout_and_slot_release(tmp_path: Path) -> None:
    # 1. Engine crash inside push_audio emits session.error + session.closed + 1011, logs error, releases slot.
    crash_eng = _GatedRealtimeEngine(fail_on_push=True)
    app_crash = build_app(
        tmp_path / "crash",
        engines={"realtime_transcription": crash_eng},
        realtime_max_sessions=1,
    )
    with TestClient(app_crash) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
            ws.send_bytes(b"\x00\x01" * 64)
            err_evt = ws_receive_json(ws)
            cls_evt = ws_receive_json(ws)
            assert err_evt["type"] == "session.error"
            assert err_evt["error"]["code"] == "engine_error"
            assert err_evt["error"]["recoverable"] is False
            assert cls_evt["type"] == "session.closed"
            assert cls_evt["reason"] == "engine_error"
            assert ws_expect_close(ws) == 1011

        # Slot must be released after crash so a new session can connect.
        crash_eng._fail_on_push = False
        with client.websocket_connect("/v1/realtime/transcription") as ws2:
            ws2.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws2)["type"] == "session.ready"
            ws2.send_json({"type": "session.stop"})
            assert ws_receive_json(ws2)["type"] == "session.closed"
            assert ws_expect_close(ws2) == 1000

    log_lines = [
        json.loads(line)
        for line in (tmp_path / "crash" / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert log_lines[0]["outcome"] == "error"
    assert log_lines[0]["ws_close_code"] == 1011
    assert log_lines[0]["error_code"] == "engine_error"

    # 2. Missing initial session.update times out cleanly with init_timeout + close 1008 and releases slot.
    app_init = build_app(
        tmp_path / "init_timeout",
        engines={"realtime_transcription": FakeRealtimeTranscriptionEngine()},
        realtime_max_sessions=1,
        realtime_init_timeout_s=0.1,
    )
    with TestClient(app_init) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            err_evt = ws_receive_json(ws)
            cls_evt = ws_receive_json(ws)
            assert err_evt["type"] == "session.error"
            assert err_evt["error"]["code"] == "init_timeout"
            assert err_evt["error"]["recoverable"] is False
            assert cls_evt["type"] == "session.closed"
            assert cls_evt["reason"] == "init_timeout"
            assert ws_expect_close(ws) == 1008

        with client.websocket_connect("/v1/realtime/transcription") as ws_ok:
            ws_ok.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws_ok)["type"] == "session.ready"
            ws_ok.send_json({"type": "session.stop"})
            assert ws_receive_json(ws_ok)["type"] == "session.closed"
            assert ws_expect_close(ws_ok) == 1000


def test_realtime_not_ready_before_warmup(tmp_path: Path) -> None:
    app = build_app(
        tmp_path / "manual",
        engines={"realtime_transcription": FakeRealtimeTranscriptionEngine()},
        warm_on_startup=False,
        retry_after_s=11,
    )
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            err = ws_receive_json(ws)
            cls = ws_receive_json(ws)
            assert err["type"] == "session.error"
            assert err["error"]["code"] == "engine_not_ready"
            assert err["error"]["retry_after_s"] == 11
            assert "retry shortly" not in err["error"]["message"].lower()
            assert "POST /admin/warm" in err["error"]["message"]
            assert cls["type"] == "session.closed"
            assert cls["reason"] == "engine_not_ready"
            assert ws_expect_close(ws) == 1013

    # With warm_on_startup=True and a failing initial warm-up, refusal advertises automatic retry and hides paths.
    class _FailWarmRealtimeEngine(FakeRealtimeTranscriptionEngine):
        async def warm(self, timeout_s: float) -> None:
            raise RuntimeError("missing /secret/realtime.onnx")

    app_auto = build_app(
        tmp_path / "auto",
        engines={"realtime_transcription": _FailWarmRealtimeEngine()},
        warm_on_startup=True,
        retry_after_s=5,
    )
    with TestClient(app_auto) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            err = ws_receive_json(ws)
            cls = ws_receive_json(ws)
            assert err["error"]["code"] == "engine_not_ready"
            assert "automatic warm-up retry is active" in err["error"]["message"].lower()
            assert "/secret/realtime.onnx" not in err["error"]["message"]
            assert cls["type"] == "session.closed"
            assert ws_expect_close(ws) == 1013


def test_realtime_await_or_disconnect_preserves_pipelined_messages_and_disconnect(tmp_path: Path) -> None:
    """Messages or disconnects arriving in the same wait as an engine call must not be discarded."""
    frame = b"\x00\x01" * 320  # 640 bytes = 20 ms

    # 1. Pipelined session.update + binary frame + session.stop without waiting for session.ready.
    app1 = build_app(tmp_path / "pipe", engines={"realtime_transcription": FakeRealtimeTranscriptionEngine(utterance_bytes=640)})

    async def _run_pipelined() -> list[dict[str, Any]]:
        await app1.state.registry.warm_all(timeout_s=2.0)
        incoming = [
            {"type": "websocket.connect"},
            {"type": "websocket.receive", "text": json.dumps({"type": "session.update", "session": {"sample_rate": 16000}})},
            {"type": "websocket.receive", "bytes": frame},
            {"type": "websocket.receive", "text": json.dumps({"type": "session.stop"})},
        ]
        idx = 0
        sent: list[dict[str, Any]] = []

        async def _receive() -> dict[str, Any]:
            nonlocal idx
            if idx < len(incoming):
                msg = incoming[idx]
                idx += 1
                return msg
            await asyncio.sleep(0.5)
            return {"type": "websocket.disconnect", "code": 1000}

        async def _send(msg: dict[str, Any]) -> None:
            sent.append(msg)

        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": "/v1/realtime/transcription",
            "raw_path": b"/v1/realtime/transcription",
            "query_string": b"",
            "headers": [],
            "state": {},
        }
        try:
            await asyncio.wait_for(app1(scope, _receive, _send), timeout=2.0)
        finally:
            await app1.state.registry.close_all()
        return sent

    sent_msgs = asyncio.run(_run_pipelined())
    json_events = [json.loads(m["text"]) for m in sent_msgs if m.get("type") == "websocket.send" and "text" in m]
    closed_events = [e for e in json_events if e.get("type") == "session.closed"]
    assert len(closed_events) == 1, f"Expected session.closed after pipelined stop, got {json_events}"
    assert closed_events[0]["reason"] == "client_stop"
    assert closed_events[0]["audio_bytes"] == len(frame)
    close_frames = [m for m in sent_msgs if m.get("type") == "websocket.close"]
    assert close_frames and close_frames[-1]["code"] == 1000

    # 2. Client disconnect immediately after session.stop must not cause RuntimeError / engine_error 500.
    class _SlowFinishSession(_FakeRealtimeSession):
        async def finish(self) -> None:
            await asyncio.sleep(0.05)
            await super().finish()

    class _SlowFinishEngine(FakeRealtimeTranscriptionEngine):
        async def open_session(self, config: RealtimeSessionConfig) -> RealtimeSession:
            return _SlowFinishSession(config, utterance_bytes=640, frame_delay_s=0.0)

    app2 = build_app(tmp_path / "stop_disc", engines={"realtime_transcription": _SlowFinishEngine()})

    async def _run_stop_then_disconnect() -> None:
        await app2.state.registry.warm_all(timeout_s=2.0)
        ready_seen = asyncio.Event()
        stage = 0

        async def _receive() -> dict[str, Any]:
            nonlocal stage
            stage += 1
            if stage == 1:
                return {"type": "websocket.connect"}
            if stage == 2:
                return {"type": "websocket.receive", "text": json.dumps({"type": "session.update", "session": {"sample_rate": 16000}})}
            if stage == 3:
                await ready_seen.wait()
                return {"type": "websocket.receive", "text": json.dumps({"type": "session.stop"})}
            # Immediately return disconnect on the same tick as audio_queue.put(None).
            return {"type": "websocket.disconnect", "code": 1001}

        async def _send(msg: dict[str, Any]) -> None:
            if msg.get("type") == "websocket.send" and "text" in msg:
                if json.loads(msg["text"]).get("type") == "session.ready":
                    ready_seen.set()

        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": "/v1/realtime/transcription",
            "raw_path": b"/v1/realtime/transcription",
            "query_string": b"",
            "headers": [],
            "state": {},
        }
        try:
            await asyncio.wait_for(app2(scope, _receive, _send), timeout=2.0)
        finally:
            await app2.state.registry.close_all()

    asyncio.run(_run_stop_then_disconnect())
    rec = json.loads((tmp_path / "stop_disc" / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["status_code"] != 500
    assert rec.get("error_code") != "engine_error"


def test_realtime_rejects_odd_and_oversized_container_first_frames(tmp_path: Path) -> None:
    """Container headers must be rejected fatally (1003) even when the first frame is odd-sized or oversized."""
    app = build_app(
        tmp_path,
        engines={"realtime_transcription": FakeRealtimeTranscriptionEngine()},
        realtime_max_frame_bytes=32,
    )
    with TestClient(app) as client:
        # 1. Odd-length WAV header (15 bytes).
        with client.websocket_connect("/v1/realtime/transcription") as ws_odd:
            ws_odd.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws_odd)["type"] == "session.ready"
            ws_odd.send_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt")
            err = ws_receive_json(ws_odd)
            assert err["error"]["code"] == "invalid_audio_format"
            assert err["error"]["recoverable"] is False
            cls = ws_receive_json(ws_odd)
            assert cls["type"] == "session.closed"
            assert cls["reason"] == "invalid_audio_format"
            assert ws_expect_close(ws_odd) == 1003

        # 2. Oversized WAV header (64 bytes > max_frame_bytes=32).
        with client.websocket_connect("/v1/realtime/transcription") as ws_big:
            ws_big.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws_big)["type"] == "session.ready"
            ws_big.send_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 48)
            err = ws_receive_json(ws_big)
            assert err["error"]["code"] == "invalid_audio_format"
            assert err["error"]["recoverable"] is False
            cls = ws_receive_json(ws_big)
            assert cls["type"] == "session.closed"
            assert cls["reason"] == "invalid_audio_format"
            assert ws_expect_close(ws_big) == 1003

        # 3. Pre-init JSON array returns invalid_message (matching docs/live-protocol.md).
        with client.websocket_connect("/v1/realtime/transcription") as ws_arr:
            ws_arr.send_text("[1, 2, 3]")
            err_arr = ws_receive_json(ws_arr)
            assert err_arr["error"]["code"] == "invalid_message"
            assert err_arr["error"]["recoverable"] is True
            ws_arr.send_json({"type": "session.stop"})
            assert ws_receive_json(ws_arr)["type"] == "session.closed"
            assert ws_expect_close(ws_arr) == 1000


def test_realtime_prefetched_is_bounded_and_replay_yields_to_feeder(tmp_path: Path) -> None:
    """Prefetched buffer must stay bounded during engine waits and yield during replay so fast engines do not overflow."""
    frame = b"\x00\x01" * 320  # 640 bytes

    class _SlowOpenEngine(FakeRealtimeTranscriptionEngine):
        def __init__(self, delay_s: float) -> None:
            super().__init__(utterance_bytes=640)
            self._open_delay_s = delay_s
            self.on_open_done: Any = None

        async def open_session(self, config: RealtimeSessionConfig) -> RealtimeSession:
            await asyncio.sleep(self._open_delay_s)
            if self.on_open_done is not None:
                self.on_open_done()
            return await super().open_session(config)

    # 1. Replay yields so 6 pipelined frames with max_queue_frames=2 and policy='close' do NOT trigger false overflow.
    app_replay = build_app(
        tmp_path / "replay",
        engines={"realtime_transcription": _SlowOpenEngine(0.04)},
        realtime_max_queue_frames=2,
        realtime_backpressure_policy="close",
    )
    with TestClient(app_replay) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            for _ in range(6):
                ws.send_bytes(frame)
            ws.send_json({"type": "session.stop"})
            events = []
            while True:
                ev = ws_receive_json(ws)
                events.append(ev)
                if ev["type"] == "session.closed":
                    break
            assert ws_expect_close(ws) == 1000
            assert not any(e.get("type") == "session.error" for e in events), f"Unexpected error events: {events}"
            assert events[-1]["reason"] == "client_stop"
            assert events[-1]["dropped_frames"] == 0
            assert events[-1]["audio_bytes"] == 6 * len(frame)

    # 2. Prefetched buffer is capped while open_session is running (does not drain unbounded messages).
    eng_cap = _SlowOpenEngine(0.06)
    app_cap = build_app(
        tmp_path / "cap",
        engines={"realtime_transcription": eng_cap},
        realtime_max_queue_frames=2,
        realtime_backpressure_policy="close",
    )

    async def _run_cap_check() -> int:
        await app_cap.state.registry.warm_all(timeout_s=2.0)
        frames_read = 0
        frames_read_when_open_finished = -1
        eng_cap.on_open_done = lambda: None

        def _record_open_done() -> None:
            nonlocal frames_read_when_open_finished
            frames_read_when_open_finished = frames_read

        eng_cap.on_open_done = _record_open_done
        stage = 0

        async def _receive() -> dict[str, Any]:
            nonlocal stage, frames_read
            stage += 1
            if stage == 1:
                return {"type": "websocket.connect"}
            if stage == 2:
                return {"type": "websocket.receive", "text": json.dumps({"type": "session.update", "session": {"sample_rate": 16000}})}
            if frames_read < 15:
                frames_read += 1
                await asyncio.sleep(0)
                return {"type": "websocket.receive", "bytes": frame}
            if frames_read == 15:
                frames_read += 1
                return {"type": "websocket.receive", "text": json.dumps({"type": "session.stop"})}
            await asyncio.sleep(0.5)
            return {"type": "websocket.disconnect", "code": 1000}

        async def _send(_msg: dict[str, Any]) -> None:
            return None

        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": "/v1/realtime/transcription",
            "raw_path": b"/v1/realtime/transcription",
            "query_string": b"",
            "headers": [],
            "state": {},
        }
        try:
            await asyncio.wait_for(app_cap(scope, _receive, _send), timeout=2.0)
        finally:
            await app_cap.state.registry.close_all()
        return frames_read_when_open_finished

    read_during_open = asyncio.run(_run_cap_check())
    assert 0 <= read_during_open <= 4, f"Expected prefetched cap near max_queue_frames=2, but {read_during_open} frames were drained during open_session"


def test_realtime_push_audio_timeout_emits_engine_timeout(tmp_path: Path) -> None:
    """A hung session.push_audio call must time out with engine_timeout and close 1011."""
    class _HungPushSession(_FakeRealtimeSession):
        async def push_audio(self, pcm_bytes: bytes) -> None:
            await asyncio.Event().wait()

    class _HungPushEngine(FakeRealtimeTranscriptionEngine):
        async def open_session(self, config: RealtimeSessionConfig) -> RealtimeSession:
            return _HungPushSession(config, utterance_bytes=640, frame_delay_s=0.0)

    app = build_app(
        tmp_path,
        engines={"realtime_transcription": _HungPushEngine()},
        health_probe_timeout_s=0.15,
        realtime_stop_flush_timeout_s=0.5,
    )
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
            ws.send_bytes(b"\x00\x01" * 64)
            err = ws_receive_json(ws, timeout_s=0.6)
            cls = ws_receive_json(ws, timeout_s=0.6)
            assert err["type"] == "session.error"
            assert err["error"]["code"] == "engine_timeout"
            assert err["error"]["recoverable"] is False
            assert cls["type"] == "session.closed"
            assert cls["reason"] == "engine_timeout"
            assert ws_expect_close(ws, timeout_s=0.6) == 1011


def test_realtime_cancelled_handler_client_disconnect_and_fatal_engine_event(tmp_path: Path) -> None:
    """Cancelled handler logs cancelled/499 (no ws_close_code); client disconnect omits ws_close_code; fatal engine error closes."""
    # 1. Cancelled WebSocket handler task (simulating uvicorn shutdown cancel).
    app_cancel = build_app(tmp_path / "cancel", engines={"realtime_transcription": FakeRealtimeTranscriptionEngine()})

    async def _run_cancel() -> None:
        await app_cancel.state.registry.warm_all(timeout_s=2.0)
        ready = asyncio.Event()
        stage = 0

        async def _receive() -> dict[str, Any]:
            nonlocal stage
            stage += 1
            if stage == 1:
                return {"type": "websocket.connect"}
            if stage == 2:
                return {"type": "websocket.receive", "text": json.dumps({"type": "session.update", "session": {"sample_rate": 16000}})}
            await asyncio.Event().wait()
            return {"type": "websocket.disconnect", "code": 1006}

        async def _send(msg: dict[str, Any]) -> None:
            if msg.get("type") == "websocket.send" and "text" in msg:
                if json.loads(msg["text"]).get("type") == "session.ready":
                    ready.set()

        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": "/v1/realtime/transcription",
            "raw_path": b"/v1/realtime/transcription",
            "query_string": b"",
            "headers": [],
            "state": {},
        }
        task = asyncio.create_task(app_cancel(scope, _receive, _send))
        try:
            await asyncio.wait_for(ready.wait(), timeout=2.0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        finally:
            await app_cancel.state.registry.close_all()

    asyncio.run(_run_cancel())
    cancel_rec = json.loads((tmp_path / "cancel" / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert cancel_rec["outcome"] == "cancelled"
    assert cancel_rec["status_code"] == 499
    assert "ws_close_code" not in cancel_rec

    # 2. Abrupt client disconnect omits ws_close_code (server sent no close frame).
    app_disc = build_app(tmp_path / "disc", engines={"realtime_transcription": FakeRealtimeTranscriptionEngine()})
    with TestClient(app_disc) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
    disc_rec = json.loads((tmp_path / "disc" / "calls.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert disc_rec["outcome"] == "cancelled"
    assert disc_rec["status_code"] == 499
    assert "ws_close_code" not in disc_rec

    # 3. Engine-emitted non-recoverable session.error is followed by session.closed and close 1011.
    class _FatalEventSession(_FakeRealtimeSession):
        async def push_audio(self, pcm_bytes: bytes) -> None:
            self._emit(
                "session.error",
                {"error": {"code": "decoder_fatal", "message": "fatal engine failure", "recoverable": False}},
            )

    class _FatalEventEngine(FakeRealtimeTranscriptionEngine):
        async def open_session(self, config: RealtimeSessionConfig) -> RealtimeSession:
            return _FatalEventSession(config, utterance_bytes=640, frame_delay_s=0.0)

    app_fatal = build_app(tmp_path / "fatal", engines={"realtime_transcription": _FatalEventEngine()})
    with TestClient(app_fatal) as client:
        with client.websocket_connect("/v1/realtime/transcription") as ws:
            ws.send_json({"type": "session.update", "session": {"sample_rate": 16000}})
            assert ws_receive_json(ws)["type"] == "session.ready"
            ws.send_bytes(b"\x00\x01" * 64)
            err = ws_receive_json(ws)
            cls = ws_receive_json(ws)
            assert err["type"] == "session.error"
            assert err["error"]["code"] == "decoder_fatal"
            assert err["error"]["recoverable"] is False
            assert cls["type"] == "session.closed"
            assert cls["reason"] == "engine_error"
            assert ws_expect_close(ws) == 1011
