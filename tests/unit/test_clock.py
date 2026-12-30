"""Tests of the Clock port (deterministic time) across the codebase.

CLAUDE.md: "now" comes from the Clock port, never datetime.now() in feature
logic; time is stored UTC (naive local wall clock for display). These tests
pin that contract: with a fake clock the RAG pipeline, metric factories,
BM25 serialisation and the full-turn metrics writer all produce exactly the
expected latencies and timestamps -- no sleeps, no wall clock, no flakiness.
"""

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from rag_mcp_server.adapters.clock.system import SystemClock
from rag_mcp_server.domain.bm25 import Bm25Index
from rag_mcp_server.domain.errors import NotFoundError
from rag_mcp_server.domain.metrics import MetricsCalculator
from rag_mcp_server.domain.points import RetrievedPoint
from rag_mcp_server.domain.retrieval import ScoredChunk
from rag_mcp_server.features.metrics.service import log_full_rag_for_turn, metrics_collector
from rag_mcp_server.features.rag.service import reset_schema_cache, run_generic_rag_with_metrics
from rag_mcp_server.schemas.metrics import RetrievalMetrics
from tests.fakes import FakeClock, FakeEmbedder, FakeEngine, FakeMetricsRepository
from tests.fakes.clock import FIXED_NOW

COLLECTION = "clock_test_collection"
QUERY = "jak wypełnić MT103?"


class SystemClockTests(unittest.TestCase):
    def test_now_returns_naive_datetime(self) -> None:
        now = SystemClock().now()
        self.assertIsInstance(now, datetime)
        self.assertIsNone(now.tzinfo)

    def test_monotonic_is_non_decreasing(self) -> None:
        clock = SystemClock()
        first = clock.monotonic()
        second = clock.monotonic()
        self.assertGreaterEqual(second, first)


class MetricsCalculatorClockTests(unittest.TestCase):
    def test_calculate_latency_ms_with_explicit_end(self) -> None:
        self.assertEqual(MetricsCalculator.calculate_latency_ms(1000.0, 1000.25), 250)

    def test_create_retrieval_metrics_honors_now(self) -> None:
        metrics = MetricsCalculator.create_retrieval_metrics(
            QUERY, COLLECTION, [RetrievedPoint(id="p1", score=0.9)], 42, now=FIXED_NOW
        )
        self.assertEqual(metrics.timestamp, FIXED_NOW.isoformat())
        self.assertEqual(metrics.num_results, 1)
        self.assertEqual(metrics.retrieved_ids, ["p1"])

    def test_create_error_metrics_honors_now(self) -> None:
        metrics = MetricsCalculator.create_error_metrics(QUERY, COLLECTION, 7, now=FIXED_NOW)
        self.assertEqual(metrics.timestamp, FIXED_NOW.isoformat())
        self.assertEqual(metrics.num_results, 0)
        self.assertEqual(metrics.avg_score, 0.0)


class ClockTestCase(unittest.TestCase):
    """Base for tests that swap the singleton metrics repository for a fake."""

    def setUp(self) -> None:
        reset_schema_cache()
        self._original_repository = metrics_collector.repository
        self.repository = FakeMetricsRepository()
        metrics_collector.attach(self.repository)

    def tearDown(self) -> None:
        metrics_collector.attach(self._original_repository)


class RagPipelineClockTests(ClockTestCase):
    """run_generic_rag_with_metrics with a fake clock.

    The success path makes exactly six monotonic() readings (total start,
    embed start/end, search start/end, total). With step=1.0 that is
    embedding=1000 ms, search=1000 ms, total=5000 ms -- asserted exactly.
    """

    def _run(self, clock: FakeClock, engine: FakeEngine) -> tuple[str, RetrievalMetrics | None]:
        return run_generic_rag_with_metrics(
            QUERY,
            COLLECTION,
            top_k=5,
            engine=engine,
            embedder=FakeEmbedder(),
            clock=clock,
        )

    def test_success_path_has_deterministic_latencies_and_timestamp(self) -> None:
        chunks = [ScoredChunk(id="p1", score=0.9, payload={"phrase": "treść odpowiedzi"})]
        clock = FakeClock()
        output, metrics = self._run(clock, FakeEngine(chunks=chunks))

        self.assertIn("DOCUMENT 1", output)
        self.assertIn("treść odpowiedzi", output)
        assert metrics is not None, "metrics should be recorded with an active repository"
        self.assertEqual(metrics.latency_ms, 5000)
        self.assertEqual(metrics.embedding_latency_ms, 1000)
        self.assertEqual(metrics.search_latency_ms, 1000)
        self.assertEqual(metrics.timestamp, FIXED_NOW.isoformat())
        self.assertEqual(metrics.strategy, "dense")
        self.assertEqual(metrics.num_results, 1)
        self.assertEqual(metrics.avg_score, 0.9)
        self.assertEqual(len(self.repository.inserted_retrieval), 1)

    def test_empty_results_path_is_deterministic(self) -> None:
        clock = FakeClock()
        output, metrics = self._run(clock, FakeEngine(chunks=[]))

        self.assertIn("No relevant documents found", output)
        assert metrics is not None, "metrics should be recorded with an active repository"
        self.assertEqual(metrics.num_results, 0)
        self.assertEqual(metrics.top_scores, [])
        self.assertEqual(metrics.latency_ms, 5000)
        self.assertEqual(metrics.timestamp, FIXED_NOW.isoformat())
        self.assertEqual(len(self.repository.inserted_retrieval), 1)

    def test_error_path_records_error_metrics_and_reraises(self) -> None:
        clock = FakeClock()
        engine = FakeEngine(error=NotFoundError("Collection not found"))

        with self.assertRaises(NotFoundError):
            self._run(clock, engine)

        self.assertEqual(len(self.repository.inserted_retrieval), 1)
        error_metrics = self.repository.inserted_retrieval[0]
        self.assertEqual(error_metrics.num_results, 0)
        self.assertEqual(error_metrics.query, QUERY)
        self.assertEqual(error_metrics.collection_name, COLLECTION)
        self.assertEqual(error_metrics.timestamp, FIXED_NOW.isoformat())

    def test_metrics_disabled_returns_none_metrics(self) -> None:
        metrics_collector.attach(None)
        clock = FakeClock()
        chunks = [ScoredChunk(id="p1", score=0.9, payload={"phrase": "treść odpowiedzi"})]
        output, metrics = self._run(clock, FakeEngine(chunks=chunks))

        self.assertIn("DOCUMENT 1", output)
        self.assertIsNone(metrics)


class FullTurnClockTests(ClockTestCase):
    """log_full_rag_for_turn: the 5-minute match window and timestamps use the injected now."""

    def _retrieval_row(self, query: str, timestamp: datetime, row_id: int = 7) -> RetrievalMetrics:
        return RetrievalMetrics(
            query=query,
            collection_name=COLLECTION,
            num_results=3,
            top_scores=[0.9, 0.8, 0.7],
            avg_score=0.8,
            latency_ms=120,
            embedding_latency_ms=10,
            search_latency_ms=20,
            strategy="dense",
            retrieved_ids=["a", "b", "c"],
            timestamp=timestamp.isoformat(),
            id=row_id,
        )

    def test_fresh_retrieval_row_is_linked_to_full_metrics(self) -> None:
        self.repository.rows = [self._retrieval_row(QUERY, FIXED_NOW)]

        log_full_rag_for_turn(QUERY, "Odpowiedź", 1500, 900, now=FIXED_NOW)

        self.assertEqual(len(self.repository.inserted_generation), 1)
        generation, retrieval_id = self.repository.inserted_generation[0]
        self.assertEqual(retrieval_id, 7)
        self.assertEqual(generation.timestamp, FIXED_NOW.isoformat())
        self.assertEqual(generation.context_length, 1500)
        self.assertEqual(len(self.repository.inserted_full), 1)
        full = self.repository.inserted_full[0]
        self.assertEqual(full.retrieval_id, 7)
        self.assertEqual(full.total_latency_ms, 900)

    def test_missing_retrieval_row_saves_generation_only(self) -> None:
        log_full_rag_for_turn(QUERY, "Odpowiedź", 1500, 900, now=FIXED_NOW)

        self.assertEqual(len(self.repository.inserted_generation), 1)
        self.assertIsNone(self.repository.inserted_generation[0][1])
        self.assertEqual(len(self.repository.inserted_full), 0)

    def test_stale_row_with_different_query_is_not_linked(self) -> None:
        stale = FIXED_NOW - timedelta(minutes=10)
        self.repository.rows = [self._retrieval_row("inne pytanie", stale)]

        log_full_rag_for_turn(QUERY, "Odpowiedź", 1500, 900, now=FIXED_NOW)

        self.assertEqual(len(self.repository.inserted_generation), 1)
        self.assertIsNone(self.repository.inserted_generation[0][1])
        self.assertEqual(len(self.repository.inserted_full), 0)


class Bm25ClockTests(unittest.TestCase):
    def _built_index(self) -> Bm25Index:
        index = Bm25Index(COLLECTION)
        index.build([("p1", "ISO 20022 standard dla płatności"), ("p2", "wiadomość MT103")])
        return index

    def test_to_dict_honors_created_at(self) -> None:
        data = self._built_index().to_dict(created_at=FIXED_NOW)
        self.assertEqual(data["created_at"], FIXED_NOW.isoformat())

    def test_save_honors_created_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bm25" / "index.json"
            self._built_index().save(path, created_at=FIXED_NOW)
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["created_at"], FIXED_NOW.isoformat())


if __name__ == "__main__":
    unittest.main()
