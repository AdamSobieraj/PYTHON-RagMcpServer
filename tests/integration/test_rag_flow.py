"""Integration tier (mocked-only): the real RAG flow through the composition root.

CLAUDE.md: integration tests run feature flows with the real composition
(``bootstrap``). Only the external boundaries (retrieval engine, embedder,
clock) are swapped, via the first-class ``bootstrap.set_*`` overrides — never
by monkeypatching module globals. The metrics repository is a REAL file store
(temp path), so the written JSONL rows are asserted like production output.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from rag_mcp_server import bootstrap
from rag_mcp_server.adapters.file.metrics_jsonl import FileMetricsRepository
from rag_mcp_server.domain.errors import NotFoundError
from rag_mcp_server.domain.retrieval import ScoredChunk
from rag_mcp_server.features.metrics.service import metrics_collector
from rag_mcp_server.features.rag.service import reset_schema_cache, run_generic_rag_with_metrics
from tests.fakes import FakeClock, FakeEmbedder, FakeEngine

QUERY = "Jak przebiega proces autoryzacji transakcji SEPA?"
COLLECTION = "iso20022_chunks"

CHUNKS = [
    ScoredChunk(
        id="point-1",
        score=0.91,
        payload={
            "phrase": "The SEPA Credit Transfer authorization flow verifies the mandate before settlement.",
            "title": "SEPA Credit Transfer — Authorization",
            "source": "docs/sepa-credit-transfer.md",
        },
    ),
    ScoredChunk(
        id="point-2",
        score=0.82,
        payload={"phrase": "The payment instruction is settled end-to-end within one business day."},
    ),
]


class RagFlowIntegrationTests(unittest.TestCase):
    """Full RAG flow: composition root -> feature service -> file metrics store."""

    def setUp(self) -> None:
        original_repository = metrics_collector.repository
        tempdir = tempfile.TemporaryDirectory(prefix="rag_flow_metrics_")
        self.addCleanup(tempdir.cleanup)
        self.metrics_file = Path(tempdir.name) / "rag_metrics.jsonl"
        metrics_collector.attach(FileMetricsRepository(str(self.metrics_file)))

        bootstrap.set_query_engine(FakeEngine(chunks=CHUNKS))
        bootstrap.set_embedder(FakeEmbedder())
        bootstrap.set_clock(FakeClock())
        self.addCleanup(bootstrap.reset_rag_resources)
        self.addCleanup(bootstrap.reset_clock)
        self.addCleanup(metrics_collector.attach, original_repository)
        reset_schema_cache()
        self.addCleanup(reset_schema_cache)

    def _metrics_rows(self) -> list[dict[str, Any]]:
        lines = self.metrics_file.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def test_success_path_returns_formatted_chunks_and_writes_metrics(self) -> None:
        output, metrics = run_generic_rag_with_metrics(QUERY, COLLECTION, top_k=5)

        # The formatted output a client (or LLM) would consume.
        self.assertIn("--- DOCUMENT 1 (Relevance: 0.9100) ---", output)
        self.assertIn("SEPA Credit Transfer — Authorization", output)
        self.assertIn("The SEPA Credit Transfer authorization flow", output)
        self.assertIn("--- DOCUMENT 2 (Relevance: 0.8200) ---", output)

        # The typed metrics object returned by the service.
        assert metrics is not None  # metrics collector is enabled (repository attached)
        self.assertEqual(metrics.num_results, 2)
        self.assertEqual(metrics.collection_name, COLLECTION)
        self.assertEqual(metrics.top_scores, [0.91, 0.82])
        self.assertEqual(metrics.retrieved_ids, ["point-1", "point-2"])

        # The REAL file store received exactly one row.
        rows = self._metrics_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["query"], QUERY)
        self.assertEqual(rows[0]["collection_name"], COLLECTION)
        self.assertEqual(rows[0]["num_results"], 2)
        self.assertEqual(rows[0]["top_scores"], [0.91, 0.82])

    def test_empty_collection_returns_no_results_message_and_zero_metrics(self) -> None:
        bootstrap.set_query_engine(FakeEngine(chunks=[]))

        output, metrics = run_generic_rag_with_metrics(QUERY, COLLECTION)

        self.assertIn("No relevant documents found in the knowledge base", output)
        assert metrics is not None
        self.assertEqual(metrics.num_results, 0)

        rows = self._metrics_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["num_results"], 0)

    def test_engine_not_found_error_is_re_raised_and_error_metrics_are_recorded(self) -> None:
        bootstrap.set_query_engine(FakeEngine(error=NotFoundError("collection 'iso20022_chunks' not found")))

        with self.assertRaises(NotFoundError) as ctx:
            run_generic_rag_with_metrics(QUERY, COLLECTION)

        self.assertIn("not found", str(ctx.exception))

        rows = self._metrics_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["num_results"], 0)
        self.assertEqual(rows[0]["collection_name"], COLLECTION)
