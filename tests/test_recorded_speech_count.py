"""Exercise request-local speaker counts through the recorded speech worker."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.engines import speech
from gateway.engines.base import TranscriptionRequest
from gateway.errors import InvalidRequestError


class FakeDiarizer:
    def __init__(self):
        self.active_count = -1
        self.process_counts = []

    def set_config(self, config):
        self.active_count = config.clustering.num_clusters

    def process(self, audio):
        self.process_counts.append(self.active_count)
        turns = [SimpleNamespace(speaker=0, start=0.0, end=1.0)]
        if self.active_count == 2:
            turns.append(SimpleNamespace(speaker=1, start=1.0, end=2.0))
        return SimpleNamespace(sort_by_start_time=lambda: turns)


@pytest.fixture
def engine(monkeypatch, tmp_path):
    worker = speech.RecordedSpeech(SimpleNamespace(
        whisper_dir=tmp_path, cpu_threads=1, speaker_segmentation="model", speaker_embedding="embedding",
    ))
    worker.diarizer = FakeDiarizer()
    worker._diarization_config = SimpleNamespace(clustering=SimpleNamespace(num_clusters=-1))
    segments = [
        SimpleNamespace(start=0.2, end=0.8, text="Trees", words=[]),
        SimpleNamespace(start=1.2, end=1.8, text="Buses", words=[]),
    ]
    worker.asr = SimpleNamespace(
        transcribe=lambda *args, **kwargs: (segments, SimpleNamespace(language="en")),
    )
    monkeypatch.setattr(speech, "_read_pcm", lambda _: range(32000))
    yield worker
    asyncio.run(worker.close())


async def _speakers(engine, minimum=None, maximum=None, diarize=True):
    req = TranscriptionRequest(
        audio_path="unused.wav", min_speakers=minimum, max_speakers=maximum, diarize=diarize
    )
    return [segment.speaker async for chunk in engine.transcribe_chunks(req) for segment in chunk.segments]


def test_exact_count_applies_to_one_request(engine):
    async def run():
        assert await _speakers(engine) == ["speaker_1", "speaker_1"]
        assert await _speakers(engine, 2, 2) == ["speaker_1", "speaker_2"]
        assert await _speakers(engine) == ["speaker_1", "speaker_1"]
        assert await _speakers(engine, 1, 1) == ["speaker_1", "speaker_1"]

    asyncio.run(run())
    assert engine.diarizer.process_counts == [-1, 2, -1, 1]


@pytest.mark.parametrize(("minimum", "maximum", "diarize"), [
    (1, None, True), (None, 2, True), (1, 2, True), (2, 2, False),
    (0, 0, True), (2**31, 2**31, True),
])
def test_unsupported_bounds_are_rejected_before_diarization(engine, minimum, maximum, diarize):
    with pytest.raises(InvalidRequestError):
        asyncio.run(_speakers(engine, minimum, maximum, diarize))
    assert engine.diarizer.process_counts == []


def test_rejects_unsatisfied_exact_count(engine):
    with pytest.raises(InvalidRequestError, match="could not produce the requested number"):
        asyncio.run(_speakers(engine, 32, 32))
    assert engine.diarizer.process_counts == [32]


def test_short_recording_requires_two_consistent_repeated_voices():
    a, b = [1, 0, 0], [0, 1, 0]
    assert speech._two_recurring_voices([a, a, b, b]) == [0, 0, 1, 1]
    assert speech._two_recurring_voices([a, b, a, b]) == [0, 1, 0, 1]
    for vectors in ([a]*4, [a, b, a, a], [a, b, a, [0, 0, 1]], [a, b, a, [0, 0, 0]],
                    [a, b, a, [0, float("nan"), 0]], [a, b, [0.6, 0.8, 0], b]):
        assert speech._two_recurring_voices(vectors) is None


def test_short_recording_preserves_overlap_long_meetings_and_known_labels(engine):
    turns = [(i*2, i*2+1, "speaker_1") for i in range(4)]
    for values, count, duration in [
        (turns, 1, 10), (turns, -1, 46), (turns[:3], -1, 10),
        ([(0, 2.5, "speaker_1"), *turns[1:]], -1, 10),
        ([(0, 1, "speaker_2"), *turns[1:]], -1, 10),
    ]:
        assert engine._check_short_turns(range(16000*duration), values, count) is values
