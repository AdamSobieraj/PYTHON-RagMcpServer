"""SSRF guard: validates user-provided URLs before any outbound fetch (CLAUDE.md).

Deliberately minimal scheme allow-list at this stage (security hardening is
out of scope for now): only ``http`` and ``https`` may leave the process.
Host allow-listing / https-only mode can be layered on later without touching
the call sites (``adapters/http/embeddings.py`` uses this exact API).
"""

from __future__ import annotations

from urllib.parse import urlsplit

from rag_mcp_server.domain.errors import ValidationError

ALLOWED_SCHEMES = ("http", "https")


def validate_outbound_url(url: str) -> str:
    """Validate an outbound URL; return the stripped URL or raise :class:`ValidationError`."""

    candidate = (url or "").strip()
    if not candidate:
        raise ValidationError("The outbound URL cannot be empty.")

    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        raise ValidationError(f"Invalid outbound URL: {url!r}") from exc

    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        allowed = ", ".join(ALLOWED_SCHEMES)
        raise ValidationError(f"URL scheme not allowed: {parts.scheme!r} (allowed: {allowed}).")

    if not parts.hostname:
        raise ValidationError(f"The outbound URL must contain a host: {url!r}")

    return candidate
