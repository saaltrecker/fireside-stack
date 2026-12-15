"""Optional API authentication for HTTP and WebSocket endpoints.

Authentication is disabled when ``FS_API_KEY`` is empty (intended for localhost
or a trusted local network only). When set, all routes except ``/healthz``
require authentication checked with constant-time comparison. HTTP routes use
bearer auth unless they declare a protocol-specific API-key header.
"""
from __future__ import annotations

import hmac

from fastapi import Request, WebSocket

from gateway.errors import UnauthorizedError, error_style_for_path


def verify_bearer_header(authorization: str | None, expected_token: str) -> bool:
    """Return True if auth is disabled or the header matches the configured bearer token."""
    if not expected_token:
        return True
    if not authorization:
        return False
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    provided = parts[1].strip()
    if not provided:
        return False
    try:
        provided_bytes = provided.encode("latin-1")
        expected_bytes = expected_token.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return hmac.compare_digest(provided_bytes, expected_bytes)


def verify_api_key_header(api_key: str | None, expected_token: str) -> bool:
    """Return True if auth is disabled or the API-key header matches the configured token."""
    if not expected_token:
        return True
    if not api_key:
        return False
    provided = api_key.strip()
    if not provided:
        return False
    try:
        provided_bytes = provided.encode("latin-1")
        expected_bytes = expected_token.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return hmac.compare_digest(provided_bytes, expected_bytes)


async def require_auth(request: Request) -> None:
    """FastAPI dependency enforcing bearer auth when ``settings.api_key`` is non-empty."""
    expected: str = request.app.state.settings.api_key
    if not verify_bearer_header(request.headers.get("authorization"), expected):
        raise UnauthorizedError(style=error_style_for_path(request.url.path))


async def require_anthropic_auth(request: Request) -> None:
    """Enforce auth for Anthropic-shaped routes, accepting ``x-api-key`` or bearer auth."""
    expected: str = request.app.state.settings.api_key
    if not expected:
        return
    if verify_api_key_header(request.headers.get("x-api-key"), expected):
        return
    if verify_bearer_header(request.headers.get("authorization"), expected):
        return
    raise UnauthorizedError(
        "Invalid or missing API key (expected x-api-key or Authorization: Bearer).",
        style=error_style_for_path(request.url.path),
    )


async def require_azure_auth(request: Request) -> None:
    """Accept Azure's API-key header only on the Azure deployment route."""
    expected: str = request.app.state.settings.api_key
    if not expected:
        return
    keys = request.headers.getlist("api-key")
    if len(keys) != 1 or not verify_api_key_header(keys[0], expected):
        raise UnauthorizedError("Invalid or missing api-key header.", auth_scheme="ApiKey")


def check_websocket_auth(websocket: WebSocket) -> bool:
    """Return True if the WebSocket upgrade request satisfies configured bearer auth."""
    expected: str = websocket.app.state.settings.api_key
    return verify_bearer_header(websocket.headers.get("authorization"), expected)
