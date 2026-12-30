"""Pure retry helper: exponential backoff + jitter, keyed off TransientError.

CLAUDE.md: "Retry logic keys off TransientError (exponential backoff +
jitter in the adapter, not in features)." This is the single retry helper --
adapters call it, features never implement their own retry loops.

The helper is pure logic: ``sleep`` is injectable so unit tests never wait.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import TypeVar

from rag_mcp_server.domain.errors import TransientError

T = TypeVar("T")


def retry_on_transient(
    operation: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    jitter_range: tuple[float, float] = (0.1, 1.5),
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``operation``, retrying only when it raises ``TransientError``.

    Backoff: ``base_delay * 2**attempt + uniform(*jitter_range)`` seconds.

    - Non-transient errors (any other exception) propagate immediately --
      retrying them is pointless.
    - When attempts are exhausted, the last ``TransientError`` is raised.

    :raises ValueError: if ``max_attempts`` is below 1.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    last_error: TransientError | None = None
    for attempt in range(max_attempts):
        try:
            return operation()
        except TransientError as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                break
            sleep(base_delay * (2**attempt) + random.uniform(*jitter_range))

    assert last_error is not None  # loop always sets it before breaking
    raise last_error
