"""Shared pytest fixtures for the whole test tree.

CLAUDE.md: tests override providers with fakes -- this is the composition-root
provider override shared by every tier: the metrics repository (used by the
cost-usage hook and lazily created adapters) is pinned to a session temp file,
so no test pollutes the working directory with ``rag_metrics.jsonl``.

The repository is pinned at import time (top level), not inside a fixture:
pytest imports conftest before the test modules, so the import-time binding in
``features.metrics.service`` (``MetricsCollector._initialize``) and the
embeddings adapter's cost-usage hook already see the pinned repository instead
of touching the working directory.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_mcp_server import bootstrap
from rag_mcp_server.adapters.file.metrics_jsonl import FileMetricsRepository

_metrics_tempdir = tempfile.TemporaryDirectory(prefix="rag_mcp_metrics_")
bootstrap.set_repository(FileMetricsRepository(str(Path(_metrics_tempdir.name) / "rag_metrics.jsonl")))


@pytest.fixture(autouse=True, scope="session")
def pinned_metrics_repository() -> Iterator[None]:
    yield
    _metrics_tempdir.cleanup()
    bootstrap.reset_repository()
