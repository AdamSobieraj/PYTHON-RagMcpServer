"""Clock port contract: every Clock implementation must satisfy these."""

import unittest
from datetime import datetime

from rag_mcp_server.adapters.clock.system import SystemClock
from rag_mcp_server.ports.clock import Clock
from tests.contracts.base import _Asserts
from tests.fakes import FakeClock


class _ClockContract(_Asserts):
    def create_clock(self) -> Clock:
        raise NotImplementedError

    def test_now_returns_a_naive_datetime(self) -> None:
        now = self.create_clock().now()
        self.assertIsInstance(now, datetime)
        self.assertIsNone(now.tzinfo)

    def test_monotonic_readings_are_non_decreasing(self) -> None:
        clock = self.create_clock()
        first = clock.monotonic()
        second = clock.monotonic()
        self.assertGreaterEqual(second, first)

    def test_repeated_now_calls_are_consistent_types(self) -> None:
        clock = self.create_clock()
        for _ in range(3):
            self.assertIsInstance(clock.now(), datetime)


class SystemClockContractTests(unittest.TestCase, _ClockContract):
    def create_clock(self) -> Clock:
        return SystemClock()


class FakeClockContractTests(unittest.TestCase, _ClockContract):
    def create_clock(self) -> Clock:
        return FakeClock()


if __name__ == "__main__":
    unittest.main()
