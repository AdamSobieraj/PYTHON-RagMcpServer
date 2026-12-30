"""Unit tests: FileMetricsRepository edge cases.

The JSONL file is shared across ALL metric types, so getters must
distinguish rows by their type key (the other getters already do:
"experiment_id", "context_length", "section"). And one corrupt row
must never kill the whole read.
"""

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from rag_mcp_server.adapters.file.metrics_jsonl import FileMetricsRepository
from rag_mcp_server.schemas.metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    RetrievalMetrics,
)
from tests.fakes.clock import FIXED_NOW, FakeClock


def _retrieval_metrics(latency_ms: int = 120) -> RetrievalMetrics:
    return RetrievalMetrics(
        query="pacs",
        collection_name="unit_coll",
        num_results=5,
        top_scores=[0.9, 0.8],
        avg_score=0.85,
        latency_ms=latency_ms,
        timestamp=FIXED_NOW.isoformat(),
        retrieved_ids=["p1"],
        strategy="hybrid",
    )


def _other_type_rows() -> list[dict[str, object]]:
    """One row per other metric type -- none of them carries "num_results"."""
    return [
        {
            **GenerationMetrics(query="q", answer="a", context_length=100, timestamp=FIXED_NOW.isoformat()).to_dict(),
            "retrieval_id": 1,
        },
        CostMetrics(
            model="test-embed",
            section="embedding",
            input_tokens=10,
            output_tokens=0,
            total_tokens=10,
            timestamp=FIXED_NOW.isoformat(),
        ).to_dict(),
        ChunkingRunMetrics(
            experiment_id="E1",
            strategy="naive",
            source="unit",
            num_chunks=10,
            timestamp=FIXED_NOW.isoformat(),
        ).to_dict(),
        FullRAGMetrics(retrieval=_retrieval_metrics(), total_latency_ms=500).to_dict(),
    ]


class FileMetricsRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo = FileMetricsRepository(file_path=str(Path(self._tmp.name) / "metrics.jsonl"), clock=FakeClock())

    def _write_rows(self, *rows: dict[str, object]) -> None:
        with open(self.repo.file_path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def test_get_retrieval_metrics_returns_only_retrieval_rows(self) -> None:
        self._write_rows(_retrieval_metrics().to_dict(), *_other_type_rows())

        rows = self.repo.get_retrieval_metrics()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].strategy, "hybrid")
        self.assertEqual(rows[0].num_results, 5)

    def test_aggregated_stats_works_with_a_single_row(self) -> None:
        # Regression: percentile() crashed with IndexError for a single sample.
        self._write_rows(_retrieval_metrics(latency_ms=120).to_dict())

        stats = self.repo.get_aggregated_stats()

        self.assertEqual(stats.total_queries, 1)
        self.assertEqual(stats.avg_latency_ms, 120.0)
        self.assertEqual(stats.p50_latency_ms, 120.0)
        self.assertEqual(stats.p95_latency_ms, 120.0)
        self.assertEqual(stats.p99_latency_ms, 120.0)

    def test_hours_filter_skips_corrupt_timestamp_rows(self) -> None:
        # Regression: one row with a bad timestamp killed the whole read
        # (ValueError in fromisoformat -> generic except -> empty result).
        fresh = _retrieval_metrics(latency_ms=100).to_dict()
        stale = _retrieval_metrics(latency_ms=200).to_dict()
        stale["timestamp"] = (FIXED_NOW - timedelta(hours=48)).isoformat()
        corrupt = _retrieval_metrics(latency_ms=300).to_dict()
        del corrupt["timestamp"]
        self._write_rows(fresh, corrupt, stale)

        rows = self.repo.get_retrieval_metrics(hours=24)

        self.assertEqual([r.latency_ms for r in rows], [100])


if __name__ == "__main__":
    unittest.main()
