"""In-memory IMetricsRepository fake capturing every insert (and serving rows).

Mirrors the real repository's read contract: ``get_retrieval_metrics`` honours
``limit`` / ``collection_name`` / ``strategy`` (the ``hours`` window is not
simulated -- rows carry test timestamps by design) and returns typed DTOs,
exactly like the real adapters.
"""

from typing import Optional

from rag_mcp_server.ports.metrics import IMetricsRepository
from rag_mcp_server.schemas.metrics import (
    ChunkingRunMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)


class FakeMetricsRepository(IMetricsRepository):
    def __init__(self) -> None:
        self.rows: list[RetrievalMetrics] = []
        self.inserted_retrieval: list[RetrievalMetrics] = []
        self.inserted_generation: list[tuple[GenerationMetrics, Optional[int]]] = []
        self.inserted_full: list[FullRAGMetrics] = []
        self.closed = False

    def initialize_schema(self) -> bool:
        return True

    def test_connection(self) -> bool:
        return True

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> Optional[int]:
        self.inserted_retrieval.append(metrics)
        self.rows.append(metrics)
        return len(self.inserted_retrieval)

    def insert_generation_metrics(
        self, metrics: GenerationMetrics, retrieval_id: Optional[int] = None
    ) -> Optional[int]:
        self.inserted_generation.append((metrics, retrieval_id))
        return len(self.inserted_generation)

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> Optional[int]:
        self.inserted_full.append(metrics)
        return len(self.inserted_full)

    def get_retrieval_metrics(
        self,
        limit: int = 100,
        collection_name: Optional[str] = None,
        hours: Optional[int] = None,
        strategy: Optional[str] = None,
    ) -> list[RetrievalMetrics]:
        rows = list(self.rows)
        if collection_name is not None:
            rows = [row for row in rows if row.collection_name == collection_name]
        if strategy is not None:
            rows = [row for row in rows if row.strategy == strategy]
        return rows[:limit]

    def get_aggregated_stats(self, hours: Optional[int] = 24, collection_name: Optional[str] = None) -> MetricsStats:
        rows = self.get_retrieval_metrics(collection_name=collection_name)
        if not rows:
            return MetricsStats(
                total_queries=0,
                avg_latency_ms=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                p99_latency_ms=0.0,
                avg_score=0.0,
                avg_results=0.0,
                queries_no_results=0,
            )
        latencies = sorted(float(row.latency_ms) for row in rows)
        scores = [float(row.avg_score) for row in rows]
        results = [int(row.num_results) for row in rows]
        return MetricsStats(
            total_queries=len(rows),
            avg_latency_ms=sum(latencies) / len(latencies),
            p50_latency_ms=latencies[len(latencies) // 2],
            p95_latency_ms=latencies[-1],
            p99_latency_ms=latencies[-1],
            avg_score=sum(scores) / len(scores),
            avg_results=sum(results) / len(results),
            queries_no_results=sum(1 for r in results if r == 0),
        )

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> Optional[int]:
        return None

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> Optional[int]:
        return None

    def close(self) -> None:
        self.closed = True
