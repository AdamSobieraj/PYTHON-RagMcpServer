"""Domain error types (pure logic, zero infrastructure imports).

CLAUDE.md contract: services raise these; adapters translate vendor/library
exceptions (boto3, qdrant-client, httpx) into them at the boundary; the
delivery layer (app/) maps them to the user-facing error envelope.

Retry logic (``shared/retry.py``) keys off :class:`TransientError` only.
"""

from __future__ import annotations


class DomainError(Exception):
    """Base class for all domain-level errors."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(DomainError):
    """Requested resource does not exist (S3 object, collection, endpoint)."""


class UnauthorizedError(DomainError):
    """Authentication or authorization failed (401/403, S3 AccessDenied)."""


class ConflictError(DomainError):
    """Operation conflicts with the current state (HTTP 409)."""


class ValidationError(DomainError):
    """Input or boundary payload does not satisfy the contract."""


class TransientError(DomainError):
    """Temporary failure (network, timeout, HTTP 429/5xx) -- safe to retry.

    Non-transient domain errors must never be raised where a retry would be
    pointless (e.g. UnauthorizedError after a 401).
    """
