"""Shared in-memory fakes, one per port (CLAUDE.md: every port has a fake).

Import from ``tests.fakes`` -- never redefine fakes inside test files.
"""

from tests.fakes.clock import FakeClock
from tests.fakes.documents import FakeS3Service
from tests.fakes.embeddings import FakeEmbedder
from tests.fakes.metrics_repository import FakeMetricsRepository
from tests.fakes.retrieval import FakeEngine

__all__ = [
    "FakeClock",
    "FakeEngine",
    "FakeEmbedder",
    "FakeMetricsRepository",
    "FakeS3Service",
]
