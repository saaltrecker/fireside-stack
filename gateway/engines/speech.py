"""CPU transcription of local PCM recordings, with optional speaker clustering."""
from __future__ import annotations

import math
import wave
from itertools import groupby
from pathlib import Path

from gateway.engines.base import TranscriptionChunk, TranscriptionEngine, TranscriptSegment, WordTiming
from gateway.engines.local import LocalWorker
from gateway.errors import InvalidRequestError


def _read_pcm(path):
    import numpy as np
    try:
        with wave.open(str(path), "rb") as wav:
            rate, channels, frames = wav.getframerate(), wav.getnchannels(), wav.getnframes()
            if wav.getsampwidth() != 2 or channels not in (1, 2) or not 8000 <= rate <= 48000:
                raise InvalidRequestError("Use 16-bit mono or stereo WAV at 8–48 kHz.")
            if not 0 < frames <= rate * 3600:
                raise InvalidRequestError("Use a nonempty WAV recording of at most one hour.")
            # Bound memory before reading bytes, even if a file header lies about its size.
            audio = np.empty(round(frames * 16000 / rate), dtype=np.float32)
            for start in range(0, frames, rate):
                n = min(rate, frames - start)
                raw = wav.readframes(n)
                if len(raw) != n * channels * 2:
                    raise InvalidRequestError("Truncated WAV data.")
                block = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).mean(axis=1)
                offset = (start // rate) * 16000
                size = min(16000, len(audio) - offset)
                audio[offset:offset+size] = np.interp(np.arange(size)*rate/16000, np.arange(n), block) / 32768
            return audio
    except (wave.Error, EOFError, ValueError) as exc:
        raise InvalidRequestError("Expected uncompressed 16-bit PCM WAV audio.") from exc


def _speaker(word, turns):
    if not turns:
        return None
    # Prefer maximum overlap, then the nearest segment for gaps in the diarizer.
    return max(turns, key=lambda t: min(word.end, t[1]) - max(word.start, t[0]))[2]


def _two_recurring_voices(vectors):
    """Only accept two repeated groups when every pair supports the split."""
    if len(vectors) < 4 or len({len(v) for v in vectors}) != 1:
        return None
    matrix = []
    for vector in vectors:
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm < 1e-8:
            return None
        matrix.append([float(x)/norm for x in vector])

    def similarity(i, j):
        return sum(a*b for a, b in zip(matrix[i], matrix[j]))

    # For nearly identical voices a fixed clustering threshold is unreliable.
    # Require every within-group pair to be closer than every cross-group pair.
    labels = [int(similarity(0, i) < 0.7) for i in range(len(matrix))]
    if min(labels.count(0), labels.count(1)) < 2:
        return None
    within, across = [], []
    for i, label in enumerate(labels):
        for j in range(i):
            (within if label == labels[j] else across).append(similarity(i, j))
    if min(within) < 0.7 or max(across) > 0.65 or min(within) - max(across) < 0.15:
        return None
    return labels


class RecordedSpeech(LocalWorker, TranscriptionEngine):
    engine_label = "local faster-whisper"

    def __init__(self, cfg):
        super().__init__(cfg.whisper_dir, cfg.cpu_threads)
        self.segmentation = cfg.speaker_segmentation
        self.embedding = cfg.speaker_embedding
        self.diarizer = None
        self._region_extractor = None
        if self.segmentation:
            self.engine_label += " + sherpa-onnx"

    def load(self):
        from faster_whisper import WhisperModel
        if not (self.directory / "tokenizer.json").is_file():
            raise RuntimeError("Missing local Whisper tokenizer")
        self.asr = WhisperModel(str(self.directory.resolve()), device="cpu", compute_type="int8",
                                local_files_only=True, cpu_threads=self.threads)
        if self.segmentation:
            import sherpa_onnx as sh
            if not all(Path(p).is_file() for p in (self.segmentation, self.embedding)):
                raise RuntimeError("Missing speaker model")
            config = sh.OfflineSpeakerDiarizationConfig(
                segmentation=sh.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sh.OfflineSpeakerSegmentationPyannoteModelConfig(model=self.segmentation),
                    num_threads=self.threads),
                embedding=sh.SpeakerEmbeddingExtractorConfig(model=self.embedding, num_threads=self.threads),
                clustering=sh.FastClusteringConfig(num_clusters=-1, threshold=0.5),
                min_duration_on=0.3, min_duration_off=0.5)
            if not config.validate():
                raise RuntimeError("Invalid diarization configuration")
            self.diarizer = sh.OfflineSpeakerDiarization(config)
            self._diarization_config = config

    def _check_short_turns(self, audio, turns, count):
        """Check collapsed, pause-separated turns in short recordings only."""
        if count not in (-1, 2) or not 4 <= len(turns) <= 16 or len(audio) > 45 * 16000:
            return turns
        if count == -1 and len({name for _, _, name in turns}) != 1:
            return turns
        regions = []
        for start, end, _ in turns:
            if regions and start < regions[-1][1]:
                return turns  # Overlap cannot be attributed from one embedding.
            if regions and start - regions[-1][1] < 0.25:
                if count == -1:
                    return turns
                # Forced clustering can introduce a cut within a continuous turn.
                regions[-1] = (regions[-1][0], end)
            else:
                regions.append((start, end))
        if len(regions) < 4 or any(not 0.75 <= end-start <= 8 for start, end in regions):
            return turns
        if self._region_extractor is None:
            import sherpa_onnx as sh
            config = sh.SpeakerEmbeddingExtractorConfig(model=self.embedding, num_threads=self.threads)
            self._region_extractor = sh.SpeakerEmbeddingExtractor(config)
        extractor = self._region_extractor
        vectors = []
        for start, end in regions:
            stream = extractor.create_stream()
            stream.accept_waveform(16000, audio[round(start*16000):round(end*16000)])
            stream.input_finished()
            if not extractor.is_ready(stream):
                return turns
            vectors.append(extractor.compute(stream))
        labels = _two_recurring_voices(vectors)
        if labels is None:
            return turns
        return [(start, end, f"speaker_{label+1}") for (start, end), label in zip(regions, labels)]

    def _begin(self, req):
        if req.diarize and self.diarizer is None:
            raise InvalidRequestError("Speaker separation requires both local ONNX models.")
        count = req.min_speakers
        if count is not None or req.max_speakers is not None:
            if not req.diarize or count is None or count < 1 or count != req.max_speakers:
                raise InvalidRequestError(
                    "For an exact speaker count, enable diarization and set equal positive min_speakers and max_speakers."
                )
            if count > 2**31 - 1:
                raise InvalidRequestError("The exact speaker count exceeds the supported integer range.")
        if req.candidate_languages:
            raise InvalidRequestError("Provide one language or leave it blank for automatic detection.")
        if req.language and req.language not in self.asr.supported_languages:
            raise InvalidRequestError("Unsupported Whisper language code.")
        audio = _read_pcm(req.audio_path)
        turns, names = [], {}
        if req.diarize:
            # Requests run serially on the local worker. Apply the count on each
            # request so a fixed count cannot carry over to an automatic request.
            count = req.min_speakers if req.min_speakers is not None else -1
            if self._diarization_config.clustering.num_clusters != count:
                self._diarization_config.clustering.num_clusters = count
                self.diarizer.set_config(self._diarization_config)
            for t in self.diarizer.process(audio).sort_by_start_time():
                name = names.setdefault(t.speaker, f"speaker_{len(names)+1}")
                turns.append((t.start, t.end, name))
            turns = self._check_short_turns(audio, turns, count)
            if count != -1 and len({label for _, _, label in turns}) != count:
                raise InvalidRequestError("The diarizer could not produce the requested number of speakers.")
        segments, info = self.asr.transcribe(audio, language=req.language, beam_size=1,
                                             word_timestamps=req.word_timestamps or req.diarize,
                                             hotwords=" ".join(req.phrase_list) or None)
        return iter(segments), info.language, len(audio) / 16000, turns

    async def transcribe_chunks(self, request):
        iterator, language, duration, turns = await self.submit(self._begin, request)
        idx = 0
        while True:
            seg = await self.submit(next, iterator, None)
            if seg is None:
                if not idx:
                    yield TranscriptionChunk(0, 1, duration, [], language, self.engine_label)
                return
            items = []
            if not seg.words:
                items.append(TranscriptSegment(idx, seg.start, seg.end, seg.text.strip(),
                                               _speaker(seg, turns), language))
            else:
                for speaker, group in groupby(seg.words, key=lambda w: _speaker(w, turns)):
                    words = list(group)
                    timings = [WordTiming(w.word, w.start, w.end, w.probability, speaker)
                               for w in words] if request.word_timestamps else []
                    items.append(TranscriptSegment(idx, words[0].start, words[-1].end,
                                                   "".join(w.word for w in words).strip(), speaker,
                                                   language, words=timings))
            yield TranscriptionChunk(idx, None, duration, items, language, self.engine_label)
            idx += 1
