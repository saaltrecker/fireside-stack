"""Typed gateway exceptions and consistent HTTP error serialization.

OpenAI-shaped routes return ``{"error": {"message", "type", "code"}}``.
Presidio and LibreTranslate routes return flat ``{"error": "...", "code": "..."}``
(with optional ``failed_items`` on translation verification failures).
"""
from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse


def error_style_for_path(path: str) -> str:
    """Return error envelope style: ``'anthropic'`` for Messages, ``'flat'`` for Presidio/LibreTranslate/Ollama, ``'openai'`` elsewhere."""
    if path.startswith("/v1/messages"):
        return "anthropic"
    if path.startswith(("/v1/pii", "/v1/translate", "/v1/detect", "/v1/languages", "/api/")):
        return "flat"
    return "openai"


class GatewayError(Exception):
    """Base error mapped cleanly to an HTTP response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        code: str = "internal_error",
        error_type: str = "gateway_error",
        headers: dict[str, str] | None = None,
        style: str = "openai",
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.error_type = error_type
        self.headers = dict(headers or {})
        self.style = style
        self.extra = dict(extra or {})

    def to_response(self) -> JSONResponse:
        if self.style == "flat":
            body: dict[str, Any] = {"error": self.message, "code": self.code}
            body.update(self.extra)
        elif self.style == "anthropic":
            err_a: dict[str, Any] = {
                "type": self.error_type,
                "message": self.message,
            }
            err_a.update(self.extra)
            body = {"type": "error", "error": err_a}
        else:
            err: dict[str, Any] = {
                "message": self.message,
                "type": self.error_type,
                "code": self.code,
            }
            err.update(self.extra)
            body = {"error": err}
        return JSONResponse(body, status_code=self.status_code, headers=self.headers)


class InvalidRequestError(GatewayError):
    def __init__(self, message: str, *, code: str = "invalid_request", style: str = "openai", extra: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=400,
            code=code,
            error_type="invalid_request_error",
            style=style,
            extra=extra,
        )


class PayloadTooLargeError(GatewayError):
    def __init__(self, message: str, *, code: str = "payload_too_large", style: str = "openai") -> None:
        super().__init__(
            message,
            status_code=413,
            code=code,
            error_type="invalid_request_error",
            style=style,
        )


class NotFoundError(GatewayError):
    def __init__(self, message: str, *, code: str = "not_found", style: str = "openai") -> None:
        super().__init__(
            message,
            status_code=404,
            code=code,
            error_type="not_found_error",
            style=style,
        )


class ConflictError(GatewayError):
    def __init__(self, message: str, *, code: str = "conflict", style: str = "openai") -> None:
        super().__init__(
            message,
            status_code=409,
            code=code,
            error_type="conflict_error",
            style=style,
        )


class EngineNotConfiguredError(GatewayError):
    def __init__(self, job: str, message: str | None = None, *, style: str = "openai") -> None:
        super().__init__(
            message or f"No engine is configured for '{job}'.",
            status_code=501,
            code="engine_not_configured",
            error_type="not_implemented_error",
            style=style,
        )


class EngineNotReadyError(GatewayError):
    def __init__(
        self,
        job: str,
        retry_after_s: int,
        detail: str | None = None,
        *,
        style: str = "openai",
        auto_retry: bool = False,
    ) -> None:
        if auto_retry:
            msg = f"Engine for '{job}' is not warmed up yet. Automatic warm-up retry is active; call POST /admin/warm or retry shortly."
        else:
            msg = f"Engine for '{job}' is not warmed up. Call POST /admin/warm."
        if detail:
            msg = f"{msg} ({detail})"
        super().__init__(
            msg,
            status_code=503,
            code="engine_not_ready",
            error_type="service_unavailable_error",
            headers={"Retry-After": str(retry_after_s)},
            style=style,
        )


class UpstreamUnavailableError(GatewayError):
    def __init__(self, message: str, *, code: str = "upstream_unavailable", style: str = "openai") -> None:
        super().__init__(
            message,
            status_code=503,
            code=code,
            error_type="service_unavailable_error",
            style=style,
        )


class UpstreamResponseError(GatewayError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "upstream_error",
        style: str = "openai",
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            code=code,
            error_type="upstream_error",
            style=style,
            extra=extra,
        )


class DeadlineExceededError(GatewayError):
    def __init__(self, job: str, deadline_s: float, *, style: str = "openai", hint: str | None = None) -> None:
        msg = f"Request for '{job}' exceeded deadline of {deadline_s:.1f}s."
        if hint:
            msg = f"{msg} {hint}"
        super().__init__(
            msg,
            status_code=504,
            code="deadline_exceeded",
            error_type="timeout_error",
            style=style,
        )


class ClientDisconnectedError(GatewayError):
    def __init__(self, job: str, *, style: str = "openai") -> None:
        super().__init__(
            f"Client disconnected before '{job}' completed.",
            status_code=499,
            code="client_disconnected",
            error_type="cancelled_error",
            style=style,
        )


class UnauthorizedError(GatewayError):
    def __init__(
        self, message: str = "Invalid or missing bearer token.", *, style: str = "openai", auth_scheme: str = "Bearer"
    ) -> None:
        super().__init__(
            message,
            status_code=401,
            code="unauthorized",
            error_type="authentication_error",
            headers={"WWW-Authenticate": auth_scheme},
            style=style,
        )
