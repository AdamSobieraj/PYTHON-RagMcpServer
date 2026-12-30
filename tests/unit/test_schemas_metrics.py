"""Unit tests: schemas.metrics DTO serialization (to_dict / to_json round-trips)."""

import json
import unittest

from rag_mcp_server.schemas.metrics import (
    ChunkingRunMetrics,
    GenerationMetrics,
    MetricsStats,
)


class GenerationMetricsSerializationTests(unittest.TestCase):
    def _dto(self) -> GenerationMetrics:
        return GenerationMetrics(
            query="pacs.008",
            answer="ISO 20022",
            context_length=1200,
            tokens_used=42,
            latency_ms=150,
            cost=0.01,
            timestamp="2026-01-02T03:04:05",
        )

    def test_to_dict_exposes_all_fields(self) -> None:
        data = self._dto().to_dict()
        self.assertEqual(data["query"], "pacs.008")
        self.assertEqual(data["tokens_used"], 42)
        self.assertEqual(data["cost"], 0.01)

    def test_to_json_round_trips(self) -> None:
        payload = json.loads(self._dto().to_json())
        self.assertEqual(payload, self._dto().to_dict())


class ChunkingRunMetricsSerializationTests(unittest.TestCase):
    def _dto(self) -> ChunkingRunMetrics:
        return ChunkingRunMetrics(
            experiment_id="E1",
            strategy="markdown",
            source="s3://bucket/file.md",
            num_chunks=37,
            timestamp="2026-01-02T03:04:05",
            chunk_size=800,
            coherence=0.91,
        )

    def test_to_dict_exposes_required_and_optional_fields(self) -> None:
        data = self._dto().to_dict()
        self.assertEqual(data["experiment_id"], "E1")
        self.assertEqual(data["num_chunks"], 37)
        self.assertEqual(data["chunk_size"], 800)
        self.assertIsNone(data["llm_calls"])  # unset optional stays None

    def test_to_json_round_trips(self) -> None:
        payload = json.loads(self._dto().to_json())
        self.assertEqual(payload, self._dto().to_dict())


class MetricsStatsSerializationTests(unittest.TestCase):
    def _dto(self) -> MetricsStats:
        return MetricsStats(
            total_queries=100,
            avg_latency_ms=120.5,
            p50_latency_ms=90.0,
            p95_latency_ms=300.0,
            p99_latency_ms=450.0,
            avg_score=0.82,
            avg_results=4.0,
            queries_no_results=2,
            per_collection={"iso20022": {"queries": 60}},
        )

    def test_to_dict_keeps_per_collection(self) -> None:
        data = self._dto().to_dict()
        self.assertEqual(data["total_queries"], 100)
        self.assertEqual(data["per_collection"], {"iso20022": {"queries": 60}})


if __name__ == "__main__":
    unittest.main()
