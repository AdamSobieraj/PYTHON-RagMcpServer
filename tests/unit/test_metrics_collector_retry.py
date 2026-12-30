"""Unit tests: MetricsCollector must not kill itself on a transient failure.

A single failed lazy initialization (e.g. Postgres still starting in a
container) must not disable metrics collection for the whole process
lifetime -- the next access retries the composition root.
"""

import unittest
from typing import Optional
from unittest import mock

from rag_mcp_server.features.metrics import service as metrics_service
from rag_mcp_server.ports.metrics import IMetricsRepository
from tests.fakes import FakeMetricsRepository


class CollectorFailureRetryTests(unittest.TestCase):
    def setUp(self) -> None:
        # The collector is a process singleton: snapshot and reset cached state.
        self._original = (metrics_service.metrics_collector._repository, metrics_service.metrics_collector._resolved)
        metrics_service.metrics_collector._repository = None
        metrics_service.metrics_collector._resolved = False

    def tearDown(self) -> None:
        metrics_service.metrics_collector._repository, metrics_service.metrics_collector._resolved = self._original

    def test_failed_initialization_is_retried_on_next_access(self) -> None:
        repo = FakeMetricsRepository()
        calls = {"n": 0}

        def flaky_factory(profile: Optional[str] = None) -> Optional[IMetricsRepository]:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Postgres not ready")
            return repo

        with mock.patch.object(metrics_service, "get_repository", side_effect=flaky_factory):
            self.assertIsNone(metrics_service.metrics_collector.repository)
            self.assertEqual(calls["n"], 1)

            self.assertIs(metrics_service.metrics_collector.repository, repo)
            self.assertEqual(calls["n"], 2)

            # A successful resolution is still cached (no third call).
            self.assertIs(metrics_service.metrics_collector.repository, repo)
            self.assertEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
