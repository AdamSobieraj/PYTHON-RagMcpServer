"""Fake for the Clock port: static ``now()`` and deterministic ``monotonic()``.

With ``start=1000.0`` and ``step=1.0`` the readings are 1000.0, 1001.0, ...
so any (start, end) pair has an exact integer-millisecond duration -- tests
assert latencies exactly, with no sleep and no wall clock.
"""

from datetime import datetime

# A single shared fixed instant so tests can assert exact ISO timestamps.
FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5)


class FakeClock:
    def __init__(
        self,
        now: datetime = FIXED_NOW,
        start: float = 1000.0,
        step: float = 1.0,
    ) -> None:
        self._now = now
        self.start = start
        self.step = step
        self.monotonic_calls = 0

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        self.monotonic_calls += 1
        return self.start + self.step * (self.monotonic_calls - 1)
