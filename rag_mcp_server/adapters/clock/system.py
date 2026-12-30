"""Adapter: system wall clock (implements ports.clock.Clock)."""

import time
from datetime import datetime


class SystemClock:
    """Wall-clock implementation backed by the system time."""

    def now(self) -> datetime:
        return datetime.now()

    def monotonic(self) -> float:
        return time.monotonic()
