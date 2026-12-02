"""OpenAI-compatible upstream ChatEngine for llama-server, LM Studio, or vLLM.

Forwards chat completion requests and model discovery to a configured local HTTP
endpoint using ``httpx.AsyncClient`` (with ``trust_env=False`` so system or
environment HTTP proxies never receive prompts). Supports an injected
``httpx.AsyncBaseTransport`` for in-process testing without opening sockets.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.engines.base import ChatEngine, EngineHealth, ModelInfo
from gateway.errors import DeadlineExceededError, UpstreamResponseError, UpstreamUnavailableError


def _pick_default_model(models: list[ModelInfo], configured: str, requested: str) -> str:
    if configured:
        return configured
    ids = [m.id for m in models if m.id]
    if requested and requested in ids:
        return requested
    for model_id in ids:
        if "embed" not in model_id.lower():
            return model_id
    if ids:
        return ids[0]
    raise UpstreamUnavailableError("Upstream server reported no models at /models.")


def _extract_error_message(body_bytes: bytes, status_code: int) -> str:
    text = body_bytes.decode("utf-8", errors="replace").strip()
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return str(err["message"])
                if isinstance(err, str) and err:
                    return err
                if parsed.get("message"):
                    return str(parsed["message"])
        except ValueError:
            pass
        return text[:400]
    return f"Upstream server returned HTTP {status_code}."


class OpenAICompatibleChatEngine(ChatEngine):
    """Forwards chat requests to an OpenAI-compatible HTTP server."""

    def __init__(
        self,
        *,
        base_url: str,
        configured_model: str = "",
        api_key: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
        models_cache_ttl_s: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._configured_model = configured_model.strip()
        self._api_key = api_key.strip()
        self._transport = transport
        self._models_cache_ttl_s = max(0.0, float(models_cache_ttl_s))
        self._client: httpx.AsyncClient | None = None
        self._known_models: list[ModelInfo] = []
        self._known_models_at: float = 0.0
        self._known_missing_models: set[str] = set()

    @property
    def engine_label(self) -> str:
        return "openai-compatible upstream"

    @property
    def is_fake(self) -> bool:
        return False

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers: dict[str, str] = {}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            # trust_env=False ensures prompts are never routed through environment or OS proxies.
            kwargs: dict[str, Any] = {
                "headers": headers,
                "follow_redirects": False,
                "trust_env": False,
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def warm(self, timeout_s: float) -> None:
        deadline_at = time.monotonic() + timeout_s
        models = await self.list_models(timeout_s=timeout_s)
        if not models and not self._configured_model:
            raise UpstreamUnavailableError("Upstream server returned an empty model list during warm-up.")
        if self._configured_model and models:
            known_ids = {m.id for m in models}
            if self._configured_model not in known_ids:
                raise UpstreamUnavailableError(
                    f"Configured FS_LLM_MODEL '{self._configured_model}' is not listed by upstream /models."
                )

        # Verify the resolved model is actually loaded and serving by running a 1-token completion.
        target_model = _pick_default_model(models, self._configured_model, "")
        rem = deadline_at - time.monotonic()
        if rem <= 0:
            raise DeadlineExceededError("chat", timeout_s)

        client = self._get_client()
        url = f"{self._base_url}/chat/completions"
        probe_payload = {
            "model": target_model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "stream": False,
        }
        try:
            resp = await client.post(
                url,
                json=probe_payload,
                headers={"X-Gateway-Warmup": "1"},
                timeout=httpx.Timeout(rem),
            )
        except httpx.TimeoutException as exc:
            raise DeadlineExceededError("chat", timeout_s) from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailableError(f"Upstream model server unreachable during warm-up ({type(exc).__name__}).") from exc

        if resp.status_code != 200:
            msg = _extract_error_message(resp.content, resp.status_code)
            raise UpstreamUnavailableError(f"Upstream warm-up completion returned HTTP {resp.status_code}: {msg}")

        try:
            parsed = resp.json()
        except ValueError as exc:
            raise UpstreamResponseError("Upstream warm-up completion returned invalid JSON.") from exc
        if not isinstance(parsed, dict) or not isinstance(parsed.get("choices"), list) or not parsed["choices"]:
            raise UpstreamResponseError("Upstream warm-up completion returned no choices.")

    async def health(self, timeout_s: float) -> EngineHealth:
        try:
            models = await self.list_models(timeout_s=timeout_s)
        except Exception as exc:
            return EngineHealth(healthy=False, model=None, error=f"{type(exc).__name__}: {exc}")
        if not models:
            return EngineHealth(healthy=False, model=None, error="Upstream /models returned no models.")
        try:
            selected = _pick_default_model(models, self._configured_model, "")
        except Exception as exc:
            return EngineHealth(healthy=False, model=None, error=str(exc))
        if self._configured_model and self._configured_model not in {m.id for m in models}:
            return EngineHealth(
                healthy=False,
                model=None,
                error=f"Configured model '{self._configured_model}' not present in upstream /models.",
            )
        return EngineHealth(healthy=True, model=selected)

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def list_models(self, timeout_s: float) -> list[ModelInfo]:
        client = self._get_client()
        url = f"{self._base_url}/models"
        try:
            resp = await client.get(url, timeout=httpx.Timeout(timeout_s))
        except httpx.TimeoutException as exc:
            raise DeadlineExceededError("chat", timeout_s) from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailableError(f"Upstream model server unreachable ({type(exc).__name__}).") from exc

        if resp.status_code != 200:
            msg = _extract_error_message(resp.content, resp.status_code)
            raise UpstreamUnavailableError(f"Upstream /models returned HTTP {resp.status_code}: {msg}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise UpstreamResponseError("Upstream /models returned invalid JSON.") from exc

        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise UpstreamResponseError("Upstream /models did not return an object with a 'data' list.")

        models: list[ModelInfo] = []
        for item in data["data"]:
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
                models.append(
                    ModelInfo(
                        id=item["id"],
                        owned_by=str(item.get("owned_by") or "local"),
                        created=int(item.get("created") or 0),
                    )
                )
        now = time.monotonic()
        prev_ids = {m.id for m in self._known_models}
        new_ids = {m.id for m in models}
        expired = (
            not self._known_models
            or self._models_cache_ttl_s == 0.0
            or (now - self._known_models_at) >= self._models_cache_ttl_s
        )
        self._known_models = models
        self._known_models_at = now
        if expired or new_ids != prev_ids:
            self._known_missing_models.clear()
        return list(models)

    async def resolve_model(
        self,
        requested_model: str,
        timeout_s: float,
        *,
        prefer_requested: bool = False,
    ) -> str:
        """Resolve the upstream model ID.

        When ``prefer_requested`` is True (used for explicit ``FS_LLM_MODEL_ALIASES`` targets),
        a matching upstream model wins over ``FS_LLM_MODEL`` so operators can route different
        aliases to distinct local models while keeping ``FS_LLM_MODEL`` as the default fallback.
        """
        if self._configured_model and not (prefer_requested and requested_model):
            return self._configured_model
        now = time.monotonic()
        cache_expired = (
            not self._known_models
            or self._models_cache_ttl_s == 0.0
            or (now - self._known_models_at) >= self._models_cache_ttl_s
        )
        known_ids = {m.id for m in self._known_models}
        unknown_requested = bool(
            requested_model
            and requested_model not in known_ids
            and requested_model not in self._known_missing_models
        )
        if cache_expired or unknown_requested:
            models = await self.list_models(timeout_s=timeout_s)
            if requested_model and requested_model not in {m.id for m in models}:
                self._known_missing_models.add(requested_model)
        else:
            models = self._known_models
        if prefer_requested and requested_model and requested_model in {m.id for m in models}:
            return requested_model
        return _pick_default_model(models, self._configured_model, requested_model)

    async def resolve_alias_target(self, target_model: str, timeout_s: float) -> str:
        return await self.resolve_model(target_model, timeout_s=timeout_s, prefer_requested=True)

    async def complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        client = self._get_client()
        url = f"{self._base_url}/chat/completions"
        try:
            resp = await client.post(url, json=payload, timeout=httpx.Timeout(timeout_s))
        except httpx.TimeoutException as exc:
            raise DeadlineExceededError("chat", timeout_s) from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailableError(f"Upstream model server unreachable ({type(exc).__name__}).") from exc

        if resp.status_code != 200:
            msg = _extract_error_message(resp.content, resp.status_code)
            if resp.status_code == 503:
                raise UpstreamUnavailableError(msg, code="upstream_unavailable")
            mapped_status = resp.status_code if resp.status_code in (400, 413, 422, 429) else 502
            raise UpstreamResponseError(msg, status_code=mapped_status, code="upstream_http_error")

        try:
            parsed = resp.json()
        except ValueError as exc:
            raise UpstreamResponseError("Upstream /chat/completions returned invalid JSON.") from exc

        if not isinstance(parsed, dict):
            raise UpstreamResponseError("Upstream /chat/completions returned a non-object JSON payload.")
        return parsed

    async def stream(self, payload: dict[str, Any], timeout_s: float) -> AsyncIterator[dict[str, Any]]:
        client = self._get_client()
        url = f"{self._base_url}/chat/completions"
        try:
            req = client.build_request("POST", url, json=payload, timeout=httpx.Timeout(timeout_s))
            resp = await client.send(req, stream=True)
        except httpx.TimeoutException as exc:
            raise DeadlineExceededError("chat", timeout_s) from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailableError(f"Upstream model server unreachable ({type(exc).__name__}).") from exc

        if resp.status_code != 200:
            try:
                body = await resp.aread()
            finally:
                await resp.aclose()
            msg = _extract_error_message(body, resp.status_code)
            if resp.status_code == 503:
                raise UpstreamUnavailableError(msg, code="upstream_unavailable")
            mapped_status = resp.status_code if resp.status_code in (400, 413, 422, 429) else 502
            raise UpstreamResponseError(msg, status_code=mapped_status, code="upstream_http_error")

        try:
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except ValueError as exc:
                    raise UpstreamResponseError("Upstream SSE stream emitted malformed JSON.") from exc
                if not isinstance(chunk, dict):
                    raise UpstreamResponseError("Upstream SSE stream emitted a non-object chunk.")
                yield chunk
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException as exc:
            raise DeadlineExceededError("chat", timeout_s) from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailableError(f"Upstream stream interrupted ({type(exc).__name__}).") from exc
        finally:
            await resp.aclose()
