"""Domain: pure retrieval-metric calculations (no I/O, no infrastructure)."""

from collections.abc import Sequence
from datetime import datetime
from typing import Optional

from rag_mcp_server.domain.points import RetrievedPoint
from rag_mcp_server.schemas.metrics import RetrievalMetrics


class MetricsCalculator:
    """Class with methods that calculate metrics"""

    @staticmethod
    def calculate_avg_score(scores: Sequence[float]) -> float:
        if not scores:
            return 0.0
        return sum(scores) / len(scores)

    @staticmethod
    def calculate_latency_ms(start_time: float, end_time: float) -> int:
        """Elapsed milliseconds between two readings of the *same* clock.

        Both readings must come from ``Clock.monotonic()`` so start and end
        share one clock (no wall-clock fallback in domain logic).
        """
        return int((end_time - start_time) * 1000)

    @staticmethod
    def extract_top_scores(points: Sequence[RetrievedPoint]) -> list[float]:
        return [point.score for point in points]

    @staticmethod
    def extract_point_ids(points: Sequence[RetrievedPoint]) -> list[str]:
        """IDs of the retrieved points (for post-hoc Recall@k evaluation)."""
        return [str(point.id) for point in points]

    @staticmethod
    def create_retrieval_metrics(
        query: str,
        collection_name: str,
        points: Sequence[RetrievedPoint] | None,
        total_latency_ms: int,
        now: datetime,
        embedding_latency_ms: Optional[int] = None,
        search_latency_ms: Optional[int] = None,
        strategy: str = "dense",
    ) -> RetrievalMetrics:
        """Factory method for RetrievalMetrics (``now`` comes from the Clock port)."""
        top_scores = MetricsCalculator.extract_top_scores(points) if points else []
        avg_score = MetricsCalculator.calculate_avg_score(top_scores)

        return RetrievalMetrics(
            query=query,
            collection_name=collection_name,
            num_results=len(points) if points else 0,
            top_scores=top_scores,
            avg_score=avg_score,
            latency_ms=total_latency_ms,
            embedding_latency_ms=embedding_latency_ms,
            search_latency_ms=search_latency_ms,
            strategy=strategy,
            retrieved_ids=MetricsCalculator.extract_point_ids(points) if points else [],
            timestamp=now.isoformat(),
        )

    @staticmethod
    def create_error_metrics(
        query: str,
        collection_name: str,
        latency_ms: int,
        now: datetime,
        strategy: str = "dense",
    ) -> RetrievalMetrics:
        """Factory method for error metrics (``now`` comes from the Clock port)."""
        return RetrievalMetrics(
            query=query,
            collection_name=collection_name,
            num_results=0,
            top_scores=[],
            avg_score=0.0,
            latency_ms=latency_ms,
            strategy=strategy,
            timestamp=now.isoformat(),
        )
