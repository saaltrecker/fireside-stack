"""Environment-based configuration for the gateway.

All settings have explicit defaults and are read through ``Settings.from_env()``.
No absolute user paths, host descriptions, or external credentials are hard-coded.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EngineChoice = Literal["none", "fake", "upstream"]
SimpleEngineChoice = Literal["none", "fake"]
BackpressurePolicy = Literal["drop_oldest", "close"]

CORE_JOBS: tuple[str, ...] = (
    "chat",
    "embeddings",
    "transcription",
    "realtime_transcription",
    "pii",
    "translation",
)
ALL_JOBS: tuple[str, ...] = (*CORE_JOBS, "images")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float for {name}: {raw!r}")
    return val


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _is_valid_model_token(val: str) -> bool:
    return len(val) <= 256 and all(0x20 <= ord(ch) <= 0x7E for ch in val)


def _parse_model_aliases(raw: str) -> dict[str, str]:
    """Parse ``FS_LLM_MODEL_ALIASES`` from a JSON object or comma-separated ``alias=target`` pairs.

    An empty target or ``*`` routes the alias to the gateway's default local model
    (``FS_LLM_MODEL`` or the first non-embedding upstream model).
    """
    text = raw.strip()
    if not text:
        return {}
    aliases: dict[str, str] = {}
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"Invalid JSON for FS_LLM_MODEL_ALIASES: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("FS_LLM_MODEL_ALIASES JSON value must be an object mapping alias -> target.")
        for k, v in parsed.items():
            if not isinstance(k, str):
                raise ValueError("FS_LLM_MODEL_ALIASES keys must be strings.")
            if v is None:
                v_str = ""
            elif isinstance(v, str):
                v_str = v.strip()
            else:
                raise ValueError(f"FS_LLM_MODEL_ALIASES target for {k!r} must be a string or null.")
            key = k.strip()
            if not key:
                raise ValueError("FS_LLM_MODEL_ALIASES keys must not be empty.")
            aliases[key] = v_str
        return aliases

    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid FS_LLM_MODEL_ALIASES entry {item!r}; expected 'alias=target'.")
        k, v = item.split("=", 1)
        key = k.strip()
        if not key:
            raise ValueError(f"Invalid FS_LLM_MODEL_ALIASES entry {item!r}; alias name is empty.")
        aliases[key] = v.strip()
    return aliases


class Settings(BaseModel):
    """Runtime configuration loaded from ``FS_*`` environment variables."""

    model_config = ConfigDict(extra="forbid")

    # Engine selection per job. Default is "none" so fake results are never served silently.
    chat_engine: EngineChoice = "none"
    embeddings_engine: Literal["none", "fake", "local"] = "none"
    transcription_engine: Literal["none", "fake", "whisper"] = "none"
    realtime_engine: SimpleEngineChoice = "none"
    pii_engine: Literal["none", "fake", "gliner"] = "none"
    translation_engine: SimpleEngineChoice = "none"
    images_engine: SimpleEngineChoice = "none"

    embed_model_dir: str = ""
    whisper_dir: str = ""
    speaker_segmentation: str = ""
    speaker_embedding: str = ""
    gliner_dir: str = ""
    cpu_threads: int = Field(default=2, ge=1, le=128)

    # Upstream OpenAI-compatible server for chat_engine="upstream" (llama-server or LM Studio).
    llm_base: str = "http://127.0.0.1:8080/v1"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_forward_reasoning_effort: bool = True
    consul_translation: bool = False
    # Optional map from client-requested model names (e.g. "gpt-4o", "claude-opus-4-8")
    # to local upstream model IDs ("" or "*" selects the gateway's default local model).
    llm_model_aliases: dict[str, str] = Field(default_factory=dict)

    # Authentication (off by default: suitable for a trusted local network / localhost only).
    api_key: str = ""

    # Lifecycle and probes.
    warm_on_startup: bool = True
    warmup_timeout_s: float = Field(default=60.0, gt=0)
    health_probe_timeout_s: float = Field(default=5.0, gt=0)
    retry_after_s: int = Field(default=5, ge=1)

    # Storage paths (relative to current working directory unless overridden via env).
    data_dir: str = "data"
    log_path: str = "data/calls.jsonl"
    tiktoken_cache_dir: str = ""

    # Chat / Responses limits.
    chat_deadline_s: float = Field(default=120.0, gt=0)

    # Embeddings limits.
    embeddings_deadline_s: float = Field(default=30.0, gt=0)
    embed_max_batch_size: int = Field(default=128, ge=1)
    embed_max_item_chars: int = Field(default=32_000, ge=1)
    embed_max_total_chars: int = Field(default=256_000, ge=1)

    # Batch and synchronous audio transcription limits.
    transcription_sync_deadline_s: float = Field(default=60.0, gt=0)
    transcription_sync_max_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    transcription_job_deadline_s: float = Field(default=3600.0, gt=0)
    transcription_job_max_bytes: int = Field(default=500 * 1024 * 1024, ge=1)

    # Live speech (WebSocket) limits.
    realtime_max_sessions: int = Field(default=4, ge=1)
    realtime_max_queue_frames: int = Field(default=32, ge=1)
    realtime_backpressure_policy: BackpressurePolicy = "drop_oldest"
    realtime_max_frame_bytes: int = Field(default=65_536, ge=2)
    realtime_init_timeout_s: float = Field(default=15.0, gt=0)
    realtime_stop_flush_timeout_s: float = Field(default=10.0, gt=0)

    # PII analysis and anonymisation limits.
    pii_deadline_s: float = Field(default=30.0, gt=0)
    pii_chunk_chars: int = Field(default=1200, ge=10)
    pii_chunk_overlap_chars: int = Field(default=200, ge=0)
    pii_max_chars: int = Field(default=100_000, ge=1)

    # Translation limits and output sanity guards.
    translation_deadline_s: float = Field(default=45.0, gt=0)
    translate_parallel: int = Field(default=2, ge=1)
    translate_max_batch_size: int = Field(default=50, ge=1)
    translate_max_item_chars: int = Field(default=10_000, ge=1)
    translate_max_total_chars: int = Field(default=100_000, ge=1)
    translate_unchanged_min_chars: int = Field(default=25, ge=1)
    translate_max_expansion_ratio: float = Field(default=4.0, gt=1.0)
    translate_max_expansion_floor_chars: int = Field(default=80, ge=1)

    # Image generation limits.
    images_deadline_s: float = Field(default=180.0, gt=0)

    @model_validator(mode="after")
    def _validate_relationships(self) -> "Settings":
        if self.embeddings_engine == "local" and not self.embed_model_dir:
            raise ValueError("Local embeddings need FS_EMBED_MODEL_DIR")
        if self.transcription_engine == "whisper" and not self.whisper_dir:
            raise ValueError("Whisper needs FS_WHISPER_DIR")
        if bool(self.speaker_segmentation) != bool(self.speaker_embedding):
            raise ValueError("Provide both speaker ONNX files or neither")
        if self.pii_engine == "gliner" and not self.gliner_dir:
            raise ValueError("GLiNER needs FS_GLINER_DIR")
        if self.api_key and not self.api_key.isascii():
            raise ValueError("api_key (FS_API_KEY) must contain ASCII characters only")
        if self.pii_chunk_overlap_chars >= self.pii_chunk_chars:
            raise ValueError("pii_chunk_overlap_chars must be strictly less than pii_chunk_chars")
        if self.embed_max_total_chars < self.embed_max_item_chars:
            raise ValueError("embed_max_total_chars must be >= embed_max_item_chars")
        if self.translate_max_total_chars < self.translate_max_item_chars:
            raise ValueError("translate_max_total_chars must be >= translate_max_item_chars")
        cleaned_aliases: dict[str, str] = {}
        for raw_alias, raw_target in self.llm_model_aliases.items():
            alias = raw_alias.strip()
            target = raw_target.strip()
            if not alias or not _is_valid_model_token(alias):
                raise ValueError(f"Invalid model alias key {raw_alias!r}: must be non-empty printable ASCII (<= 256 chars).")
            if target and not _is_valid_model_token(target):
                raise ValueError(
                    f"Invalid model alias target {raw_target!r} for {alias!r}: must be printable ASCII (<= 256 chars)."
                )
            cleaned_aliases[alias] = target
        self.llm_model_aliases = cleaned_aliases
        return self

    def resolved_data_dir(self) -> Path:
        return Path(self.data_dir)

    def resolved_log_path(self) -> Path:
        return Path(self.log_path)

    @classmethod
    def from_env(cls) -> "Settings":
        default_group = _env_str("FS_ENGINES", "none").lower()
        if default_group not in ("none", "fake"):
            raise ValueError(f"FS_ENGINES must be 'none' or 'fake', got {default_group!r}")

        def _job_choice(env_name: str, fallback: str) -> str:
            raw = _env_str(env_name, "")
            return raw.lower() if raw else fallback

        data_dir = _env_str("FS_DATA_DIR", "data")
        default_log = str(Path(data_dir) / "calls.jsonl")

        return cls(
            chat_engine=_job_choice("FS_CHAT_ENGINE", default_group),  # type: ignore[arg-type]
            embeddings_engine=_job_choice("FS_EMBEDDINGS_ENGINE", default_group),  # type: ignore[arg-type]
            transcription_engine=_job_choice("FS_TRANSCRIPTION_ENGINE", default_group),  # type: ignore[arg-type]
            realtime_engine=_job_choice("FS_REALTIME_ENGINE", default_group),  # type: ignore[arg-type]
            pii_engine=_job_choice("FS_PII_ENGINE", default_group),  # type: ignore[arg-type]
            translation_engine=_job_choice("FS_TRANSLATION_ENGINE", default_group),  # type: ignore[arg-type]
            # Image generation stays unconfigured unless explicitly enabled.
            images_engine=_job_choice("FS_IMAGES_ENGINE", "none"),  # type: ignore[arg-type]
            embed_model_dir=_env_str("FS_EMBED_MODEL_DIR", ""),
            whisper_dir=_env_str("FS_WHISPER_DIR", ""),
            speaker_segmentation=_env_str("FS_SPEAKER_SEGMENTATION", ""),
            speaker_embedding=_env_str("FS_SPEAKER_EMBEDDING", ""),
            gliner_dir=_env_str("FS_GLINER_DIR", ""),
            cpu_threads=_env_int("FS_CPU_THREADS", 2),
            llm_base=_env_str("FS_LLM_BASE", "http://127.0.0.1:8080/v1"),
            llm_model=_env_str("FS_LLM_MODEL", ""),
            llm_api_key=_env_str("FS_LLM_API_KEY", ""),
            llm_forward_reasoning_effort=_env_bool("FS_LLM_FORWARD_REASONING_EFFORT", True),
            consul_translation=_env_bool("FS_CONSUL_TRANSLATION", False),
            llm_model_aliases=_parse_model_aliases(_env_str("FS_LLM_MODEL_ALIASES", "")),
            api_key=_env_str("FS_API_KEY", ""),
            warm_on_startup=_env_bool("FS_WARM_ON_STARTUP", True),
            warmup_timeout_s=_env_float("FS_WARMUP_TIMEOUT_S", 60.0),
            health_probe_timeout_s=_env_float("FS_HEALTH_PROBE_TIMEOUT_S", 5.0),
            retry_after_s=_env_int("FS_RETRY_AFTER_S", 5),
            data_dir=data_dir,
            log_path=_env_str("FS_LOG_PATH", default_log),
            tiktoken_cache_dir=_env_str("FS_TIKTOKEN_CACHE_DIR", ""),
            chat_deadline_s=_env_float("FS_CHAT_DEADLINE_S", 120.0),
            embeddings_deadline_s=_env_float("FS_EMBEDDINGS_DEADLINE_S", 30.0),
            embed_max_batch_size=_env_int("FS_EMBED_MAX_BATCH_SIZE", 128),
            embed_max_item_chars=_env_int("FS_EMBED_MAX_ITEM_CHARS", 32_000),
            embed_max_total_chars=_env_int("FS_EMBED_MAX_TOTAL_CHARS", 256_000),
            transcription_sync_deadline_s=_env_float("FS_TRANSCRIPTION_SYNC_DEADLINE_S", 60.0),
            transcription_sync_max_bytes=_env_int("FS_TRANSCRIPTION_SYNC_MAX_BYTES", 10 * 1024 * 1024),
            transcription_job_deadline_s=_env_float("FS_TRANSCRIPTION_JOB_DEADLINE_S", 3600.0),
            transcription_job_max_bytes=_env_int("FS_TRANSCRIPTION_JOB_MAX_BYTES", 500 * 1024 * 1024),
            realtime_max_sessions=_env_int("FS_REALTIME_MAX_SESSIONS", 4),
            realtime_max_queue_frames=_env_int("FS_REALTIME_MAX_QUEUE_FRAMES", 32),
            realtime_backpressure_policy=_env_str("FS_REALTIME_BACKPRESSURE_POLICY", "drop_oldest").lower(),  # type: ignore[arg-type]
            realtime_max_frame_bytes=_env_int("FS_REALTIME_MAX_FRAME_BYTES", 65_536),
            realtime_init_timeout_s=_env_float("FS_REALTIME_INIT_TIMEOUT_S", 15.0),
            realtime_stop_flush_timeout_s=_env_float("FS_REALTIME_STOP_FLUSH_TIMEOUT_S", 10.0),
            pii_deadline_s=_env_float("FS_PII_DEADLINE_S", 30.0),
            pii_chunk_chars=_env_int("FS_PII_CHUNK_CHARS", 1200),
            pii_chunk_overlap_chars=_env_int("FS_PII_CHUNK_OVERLAP_CHARS", 200),
            pii_max_chars=_env_int("FS_PII_MAX_CHARS", 100_000),
            translation_deadline_s=_env_float("FS_TRANSLATION_DEADLINE_S", 45.0),
            translate_parallel=_env_int("FS_TRANSLATE_PARALLEL", 2),
            translate_max_batch_size=_env_int("FS_TRANSLATE_MAX_BATCH_SIZE", 50),
            translate_max_item_chars=_env_int("FS_TRANSLATE_MAX_ITEM_CHARS", 10_000),
            translate_max_total_chars=_env_int("FS_TRANSLATE_MAX_TOTAL_CHARS", 100_000),
            translate_unchanged_min_chars=_env_int("FS_TRANSLATE_UNCHANGED_MIN_CHARS", 25),
            translate_max_expansion_ratio=_env_float("FS_TRANSLATE_MAX_EXPANSION_RATIO", 4.0),
            translate_max_expansion_floor_chars=_env_int("FS_TRANSLATE_MAX_EXPANSION_FLOOR_CHARS", 80),
            images_deadline_s=_env_float("FS_IMAGES_DEADLINE_S", 180.0),
        )
