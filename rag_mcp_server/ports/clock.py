"""Port: clock.

"now" always comes from the Clock port, never ``datetime.now()`` inside
feature/domain logic (testability via a fake clock).
"""

from datetime import datetime
from typing import Protocol


class Clock(Protocol):
    """Wall-clock provider contract (structural typing)."""

    def now(self) -> datetime:
        """Current local time (naive), matching the existing schema."""
        ...

    def monotonic(self) -> float:
        """Monotonic clock (seconds) for durations and latency measurement."""
        ...
