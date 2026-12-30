"""Unit tests: shared.retry (pure logic, injectable sleep)."""

import unittest

from rag_mcp_server.domain.errors import TransientError, ValidationError
from rag_mcp_server.shared.retry import retry_on_transient


class RetryOnTransientTests(unittest.TestCase):
    def test_success_first_attempt_no_sleep(self) -> None:
        sleeps: list[float] = []
        result = retry_on_transient(lambda: 42, sleep=sleeps.append)
        self.assertEqual(result, 42)
        self.assertEqual(sleeps, [])

    def test_success_after_transient_error_sleeps_once(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}

        def operation() -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise TransientError("timeout")
            return "ok"

        result = retry_on_transient(
            operation,
            max_attempts=3,
            base_delay=1.0,
            sleep=sleeps.append,
        )
        self.assertEqual(result, "ok")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(sleeps), 1)
        # base_delay * 2**0 + uniform(0.1, 1.5)
        self.assertGreaterEqual(sleeps[0], 1.0)
        self.assertLessEqual(sleeps[0], 2.5)

    def test_exponential_backoff_between_attempts(self) -> None:
        sleeps: list[float] = []

        def operation() -> None:
            raise TransientError("down")

        with self.assertRaises(TransientError):
            retry_on_transient(
                operation,
                max_attempts=3,
                base_delay=1.0,
                sleep=sleeps.append,
            )

        self.assertEqual(len(sleeps), 2)
        # first: 1.0 * 2**0 + jitter; second: 1.0 * 2**1 + jitter
        self.assertGreaterEqual(sleeps[0], 1.0)
        self.assertLessEqual(sleeps[0], 2.5)
        self.assertGreaterEqual(sleeps[1], 2.0)
        self.assertLessEqual(sleeps[1], 3.5)

    def test_non_transient_error_propagates_immediately_without_retry(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}

        def operation() -> None:
            calls["n"] += 1
            raise ValidationError("bad payload")

        with self.assertRaises(ValidationError):
            retry_on_transient(operation, max_attempts=5, sleep=sleeps.append)

        self.assertEqual(calls["n"], 1)
        self.assertEqual(sleeps, [])

    def test_exhausted_attempts_raise_last_transient_error(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}

        def operation() -> None:
            calls["n"] += 1
            raise TransientError(f"down-{calls['n']}")

        with self.assertRaises(TransientError) as ctx:
            retry_on_transient(operation, max_attempts=4, base_delay=0.01, sleep=sleeps.append)

        self.assertEqual(calls["n"], 4)
        self.assertEqual(len(sleeps), 3)
        self.assertIn("down-4", str(ctx.exception))

    def test_max_attempts_below_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            retry_on_transient(lambda: 1, max_attempts=0)


if __name__ == "__main__":
    unittest.main()
