"""IMetricsRepository contract: every implementation (fake + real file store) satisfies these.

The real implementation (``FileMetricsRepository``) writes to a per-test temp
file -- the same suite then holds both adapters to one behaviour.
"""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from rag_mcp_server.adapters.file.metrics_jsonl import FileMetricsRepository
from rag_mcp_server.ports.metrics import IMetricsRepository
from rag_mcp_server.schemas.metrics import (
    FullRAGMetrics,
    GenerationMetrics,
    RetrievalMetrics,
)
from tests.contracts.base import _Asserts
from tests.fakes import FakeMetricsRepository
from tests.fakes.clock import FIXED_NOW

COLLECTION_A = "contract_coll_a"
COLLECTION_B = "contract_coll_b"


def _retrieval(
    query: str,
    collection_name: str,
    num_results: int,
    latency_ms: int,
    strategy: str = "dense",
    timestamp: str | None = None,
) -> RetrievalMetrics:
    return RetrievalMetrics(
        query=query,
        collection_name=collection_name,
        num_results=num_results,
        top_scores=[0.9] if num_results else [],
        avg_score=0.9 if num_results else 0.0,
        latency_ms=latency_ms,
        timestamp=timestamp if timestamp is not None else FIXED_NOW.isoformat(),
        strategy=strategy,
    )


class _MetricsRepositoryContract(_Asserts):
    def create_repository(self) -> IMetricsRepository:
        raise NotImplementedError

    def test_initialize_schema_succeeds(self) -> None:
        self.assertTrue(self.create_repository().initialize_schema())

    def test_connection_test_succeeds(self) -> None:
        self.assertTrue(self.create_repository().test_connection())

    def test_insert_retrieval_returns_an_id(self) -> None:
        repository = self.create_repository()
        record_id = repository.insert_retrieval_metrics(_retrieval("q1", COLLECTION_A, 3, 100))
        self.assertIsNotNone(record_id)

    def test_inserted_retrieval_row_is_readable(self) -> None:
        repository = self.create_repository()
        repository.insert_retrieval_metrics(_retrieval("pytanie A", COLLECTION_A, 3, 100))

        rows = repository.get_retrieval_metrics()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.query, "pytanie A")
        self.assertEqual(row.collection_name, COLLECTION_A)
        self.assertEqual(row.num_results, 3)

    def test_collection_name_filter_is_applied(self) -> None:
        repository = self.create_repository()
        repository.insert_retrieval_metrics(_retrieval("q1", COLLECTION_A, 1, 50))
        repository.insert_retrieval_metrics(_retrieval("q2", COLLECTION_B, 2, 70))

        self.assertEqual(len(repository.get_retrieval_metrics(collection_name=COLLECTION_A)), 1)
        self.assertEqual(len(repository.get_retrieval_metrics(collection_name=COLLECTION_B)), 1)
        self.assertEqual(len(repository.get_retrieval_metrics(collection_name="missing")), 0)

    def test_strategy_filter_is_applied(self) -> None:
        repository = self.create_repository()
        repository.insert_retrieval_metrics(_retrieval("q1", COLLECTION_A, 1, 50, strategy="dense"))
        repository.insert_retrieval_metrics(_retrieval("q2", COLLECTION_A, 2, 70, strategy="hybrid"))

        self.assertEqual(len(repository.get_retrieval_metrics(strategy="dense")), 1)
        self.assertEqual(len(repository.get_retrieval_metrics(strategy="hybrid")), 1)

    def test_limit_is_applied(self) -> None:
        repository = self.create_repository()
        for i in range(5):
            repository.insert_retrieval_metrics(_retrieval(f"q{i}", COLLECTION_A, 1, 10 * (i + 1)))

        self.assertEqual(len(repository.get_retrieval_metrics(limit=3)), 3)

    def test_generation_insert_returns_an_id(self) -> None:
        repository = self.create_repository()
        # Real implementations enforce a foreign key to the retrieval row,
        # so the id is taken from an actual insert (fake/file stores accept any).
        retrieval_id = repository.insert_retrieval_metrics(_retrieval("q1", COLLECTION_A, 3, 100))
        record_id = repository.insert_generation_metrics(
            GenerationMetrics(query="q", answer="a", timestamp=FIXED_NOW.isoformat()),
            retrieval_id=retrieval_id,
        )
        self.assertIsNotNone(record_id)

    def test_full_metrics_insert_returns_an_id(self) -> None:
        repository = self.create_repository()
        retrieval_id = repository.insert_retrieval_metrics(_retrieval("q1", COLLECTION_A, 3, 100))
        record_id = repository.insert_full_metrics(
            FullRAGMetrics(
                retrieval=_retrieval("q1", COLLECTION_A, 3, 100),
                generation=GenerationMetrics(query="q1", answer="a", timestamp=FIXED_NOW.isoformat()),
                total_latency_ms=150,
                retrieval_id=retrieval_id,
            )
        )
        self.assertIsNotNone(record_id)

    def test_aggregated_stats_reflect_inserted_rows(self) -> None:
        # Fresh timestamps (real now): the real store's stats use a rolling
        # hours window (default 24h) and must include these rows.
        repository = self.create_repository()
        now_iso = datetime.now().isoformat()
        repository.insert_retrieval_metrics(_retrieval("q1", COLLECTION_A, 3, 100, timestamp=now_iso))
        repository.insert_retrieval_metrics(_retrieval("q2", COLLECTION_A, 0, 300, timestamp=now_iso))

        stats = repository.get_aggregated_stats()
        self.assertEqual(stats.total_queries, 2)
        self.assertEqual(stats.avg_latency_ms, 200.0)
        self.assertEqual(stats.avg_results, 1.5)
        self.assertEqual(stats.queries_no_results, 1)

    def test_close_does_not_raise(self) -> None:
        repository = self.create_repository()
        repository.close()


class FakeMetricsRepositoryContractTests(unittest.TestCase, _MetricsRepositoryContract):
    def create_repository(self) -> IMetricsRepository:
        return FakeMetricsRepository()


class FileMetricsRepositoryContractTests(unittest.TestCase, _MetricsRepositoryContract):
    def create_repository(self) -> IMetricsRepository:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return FileMetricsRepository(str(Path(tmp.name) / "rag_metrics.jsonl"))


if __name__ == "__main__":
    unittest.main()
