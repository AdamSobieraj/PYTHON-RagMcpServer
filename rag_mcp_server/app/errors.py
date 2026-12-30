"""App layer: mapping domain errors to user-facing MCP tool messages.

MCP tools return strings (not structured HTTP responses), so the delivery
layer catches ``DomainError`` subclasses raised by the services and
translates them into short, operator-readable English messages. The
detailed technical message from the domain error is kept as context.
"""

from rag_mcp_server.domain.errors import (
    ConflictError,
    DomainError,
    NotFoundError,
    TransientError,
    UnauthorizedError,
    ValidationError,
)


def format_tool_error(error: DomainError) -> str:
    """Build the user-facing tool result for a domain error."""
    message = error.message
    if isinstance(error, NotFoundError):
        return f"Resource not found: {message}"
    if isinstance(error, UnauthorizedError):
        return f"Access denied: {message}"
    if isinstance(error, TransientError):
        return f"The service is temporarily unavailable, please try again in a moment. {message}"
    if isinstance(error, ValidationError):
        return f"Invalid parameters: {message}"
    if isinstance(error, ConflictError):
        return f"Conflict: {message}"
    return f"Error: {message}"
