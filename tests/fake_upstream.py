"""In-process fake OpenAI-compatible upstream server for chat and Responses tests.

Uses a small FastAPI app connected via ``httpx.ASGITransport`` so no sockets are
opened and tests run completely offline without external processes.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


class ScriptedUpstream:
    """In-process OpenAI-compatible server with deterministic scripted responses."""

    def __init__(self, *, models: list[str] | None = None) -> None:
        self.models: list[str] = list(models) if models is not None else ["text-embedding-nomic", "local-test-llm"]
        self.requests: list[dict[str, Any]] = []
        self.warmup_requests: list[dict[str, Any]] = []
        self.models_requests: int = 0
        self.cancelled_requests: int = 0
        self.healthy: bool = True
        self.fail_warmup_completion: bool = False
        self._queue: deque[Callable[[dict[str, Any]], Any]] = deque()
        self.app = self._build_app()

    @property
    def base_url(self) -> str:
        return "http://upstream.local/v1"

    def transport(self) -> httpx.ASGITransport:
        return httpx.ASGITransport(app=self.app)

    def push_json(
        self,
        *,
        content: str | None = "Hello from upstream",
        reasoning_content: str | None = None,
        reasoning: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        model: str | None = None,
        usage: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        status_code: int = 200,
        delay_s: float = 0.0,
        started_event: asyncio.Event | None = None,
        block_until_cancelled: bool = False,
        raw_body: Any = None,
    ) -> None:
        async def _handler(req_body: dict[str, Any]) -> JSONResponse:
            if started_event is not None:
                started_event.set()
            if block_until_cancelled:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.cancelled_requests += 1
                    raise
            if delay_s > 0:
                try:
                    await asyncio.sleep(delay_s)
                except asyncio.CancelledError:
                    self.cancelled_requests += 1
                    raise
            if raw_body is not None:
                return JSONResponse(raw_body, status_code=status_code)
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning_content is not None:
                msg["reasoning_content"] = reasoning_content
            if reasoning is not None:
                msg["reasoning"] = reasoning
            if tool_calls is not None:
                msg["tool_calls"] = tool_calls
            fr = finish_reason if finish_reason is not None else ("tool_calls" if tool_calls else "stop")
            payload: dict[str, Any] = {
                "id": f"chatcmpl-test-{len(self.requests)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model or req_body.get("model") or "local-test-llm",
                "choices": [{"index": 0, "message": msg, "finish_reason": fr}],
                "usage": usage or {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            }
            return JSONResponse(payload, status_code=status_code)

        self._queue.append(_handler)

    def push_stream(
        self,
        chunks: list[dict[str, Any]],
        *,
        delay_per_chunk_s: float = 0.0,
    ) -> None:
        async def _handler(req_body: dict[str, Any]) -> StreamingResponse:
            async def _gen() -> AsyncIterator[str]:
                try:
                    for ch in chunks:
                        if delay_per_chunk_s > 0:
                            await asyncio.sleep(delay_per_chunk_s)
                        yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                except asyncio.CancelledError:
                    self.cancelled_requests += 1
                    raise

            return StreamingResponse(_gen(), media_type="text/event-stream")

        self._queue.append(_handler)

    def _build_app(self) -> FastAPI:
        app = FastAPI()

        @app.get("/v1/models")
        async def list_models() -> JSONResponse:
            self.models_requests += 1
            if not self.healthy:
                return JSONResponse({"error": {"message": "upstream down"}}, status_code=503)
            return JSONResponse(
                {
                    "object": "list",
                    "data": [{"id": m, "object": "model", "owned_by": "local", "created": 1700000000} for m in self.models],
                }
            )

        @app.post("/v1/chat/completions")
        async def chat(request: Request) -> Any:
            body = await request.json()
            if request.headers.get("x-gateway-warmup") == "1":
                self.warmup_requests.append(body)
                if not self.healthy or self.fail_warmup_completion:
                    return JSONResponse({"error": {"message": "model not loaded"}}, status_code=503)
                return JSONResponse(
                    {
                        "id": "chatcmpl-warmup",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": body.get("model") or "local-test-llm",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "length",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                )

            self.requests.append(body)
            if not self.healthy:
                return JSONResponse({"error": {"message": "upstream down"}}, status_code=503)
            if self._queue:
                handler = self._queue.popleft()
                return await handler(body)
            return JSONResponse(
                {
                    "id": "chatcmpl-default",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model") or "local-test-llm",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Default upstream reply"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                }
            )

        return app


class _SlowSSEStream(httpx.AsyncByteStream):
    """Stream that emits one SSE chunk and then sleeps until cancelled or closed."""

    def __init__(self, first_chunk: dict[str, Any], delay_s: float, on_cancel: Callable[[], None]) -> None:
        self._first_chunk = first_chunk
        self._delay_s = delay_s
        self._on_cancel = on_cancel
        self._closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(self._first_chunk)}\n\n".encode("utf-8")
        try:
            await asyncio.sleep(self._delay_s)
            yield b"data: [DONE]\n\n"
        except asyncio.CancelledError:
            self._on_cancel()
            raise

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            self._on_cancel()


class SlowStreamTransport(httpx.AsyncBaseTransport):
    """Custom httpx transport that genuinely streams chunk-by-chunk and records stream closure/cancellation."""

    def __init__(self, *, model: str = "local-test-llm", delay_s: float = 5.0) -> None:
        self._model = model
        self._delay_s = delay_s
        self.stream_closed_or_cancelled: int = 0

    def _mark_closed(self) -> None:
        self.stream_closed_or_cancelled += 1

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": self._model, "object": "model", "owned_by": "local"}]},
            )
        if request.headers.get("x-gateway-warmup") == "1":
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-warmup",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self._model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "length"}],
                },
            )
        first = {
            "id": "chatcmpl-slow-1",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self._model,
            "choices": [{"index": 0, "delta": {"content": "Part1"}, "finish_reason": None}],
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowSSEStream(first, self._delay_s, self._mark_closed),
        )
