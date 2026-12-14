"""Optional offline model adapters."""
from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gateway.engines.base import (
    EmbeddingEngine, EmbeddingInfo, EmbeddingResult, EngineHealth, PIIEngine, PIIEntity,
)
from gateway.errors import InvalidRequestError


class LocalWorker:
    """Load optional models only at warm-up, serialize native calls off the event loop."""

    def __init__(self, directory, threads):
        self.directory = Path(directory).expanduser()
        self.threads = threads
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fireside")
        self._ready = False

    async def submit(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    def _prepare(self):
        if self._ready:
            return
        if not self.directory.is_dir():
            raise RuntimeError("Model folder not found. Check the configured local directory.")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        try:
            self.load()
        except ImportError as exc:
            raise RuntimeError("Missing optional dependency. Install the matching engine requirements.") from exc
        except Exception as exc:
            raise RuntimeError("Cannot load local model. Check files, format and available memory.") from exc
        self._ready = True

    async def warm(self, timeout_s):
        await self.submit(self._prepare)

    async def health(self, timeout_s):
        return EngineHealth(self._ready and self.directory.is_dir(), self.engine_label)

    async def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._ready = False


class LocalEmbedding(LocalWorker, EmbeddingEngine):
    engine_label = "local sentence transformer"

    def load(self):
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(self.threads)
        self.model = SentenceTransformer(str(self.directory.resolve()), device="cpu",
                                         local_files_only=True, trust_remote_code=False,
                                         model_kwargs={"use_safetensors": True})
        self.model.max_seq_length = min(512, self.model.max_seq_length)
        self._info = EmbeddingInfo("local-sentence-transformer", self.model.get_sentence_embedding_dimension(),
                                   max_input_tokens=self.model.max_seq_length)

    def info(self):
        return self._info

    def _encode(self, texts, input_type):
        # Reject oversize items rather than silently discarding the end of a statement.
        if input_type == "query":
            texts = ["query: " + t for t in texts]
        elif input_type == "document":
            texts = ["passage: " + t for t in texts]
        for text in texts:
            if len(self.model.tokenizer.encode(text)) > self.model.max_seq_length:
                raise InvalidRequestError("Split input into shorter passages for this embedding model.",
                                          code="input_too_long")
        return self.model.encode(texts, batch_size=2, normalize_embeddings=True, show_progress_bar=False).tolist()

    async def embed(self, texts, *, input_type, timeout_s):
        return EmbeddingResult(await self.submit(self._encode, texts, input_type), self.info().model)


class LocalPII(LocalWorker, PIIEngine):
    engine_label = "local GLiNER"
    labels = {"person": "PERSON", "address": "LOCATION", "email": "EMAIL_ADDRESS", "phone number": "PHONE_NUMBER"}

    def load(self):
        import torch
        from gliner import GLiNER
        torch.set_num_threads(self.threads)
        self.model = GLiNER.from_pretrained(str(self.directory.resolve()), local_files_only=True)

    def supported_entities(self):
        return frozenset(self.labels.values())

    def _predict(self, text, labels):
        predictions = self.model.predict_entities(text, labels, threshold=0.4)
        return [PIIEntity(self.labels[p["label"]], int(p["start"]), int(p["end"]), float(p["score"]))
                for p in predictions if p["label"] in labels]

    async def analyze_chunk(self, text, *, language, entities, timeout_s):
        spans = []
        labels = [k for k, v in self.labels.items() if not entities or v in entities]
        if labels and text.strip():
            spans.extend(await self.submit(self._predict, text, labels))
        return spans
