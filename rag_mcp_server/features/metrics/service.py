"""Feature: metrics collection for RAG turns.

Uses the IMetricsRepository port - it doesn't know which concrete
storage it is (Postgres, JSONL file, ...).
"""

from datetime import datetime
from typing import Optional

import structlog

from rag_mcp_server.bootstrap import get_clock, get_repository
from rag_mcp_server.ports.metrics import IMetricsRepository
from rag_mcp_server.schemas.metrics import (
    ChunkingRunMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    RetrievalMetrics,
)

logger = structlog.get_logger()


# Note: metrics are always active (no enabling flag).
# The only guard: as long as the metrics repository is available
# (e.g. Postgres is up) - see MetricsCollector.is_enabled().


class MetricsCollector:
    """
    Singleton for collecting metrics.

    Uses IMetricsRepository - it doesn't know which concrete database it is!
    """

    _instance: "MetricsCollector | None" = None
    _repository: Optional[IMetricsRepository] = None
    _resolved: bool = False

    def __new__(cls) -> "MetricsCollector":
        if cls._instance is None:
            cls._instance = super(MetricsCollector, cls).__new__(cls)
        return cls._instance

    def _ensure_repository(self) -> Optional[IMetricsRepository]:
        """Resolve the repository lazily - never at import time.

        A successful resolution is cached; a failed one is NOT - a transient
        failure (e.g. Postgres still starting in a container) must not disable
        metrics collection for the whole process lifetime.
        """
        if self._resolved:
            return self._repository

        try:
            # We use the composition root - we don't know whether
            # it's Postgres or File!
            self._repository = get_repository()
            self._resolved = True
            logger.info("Metrics collector zainicjalizowany")
        except Exception as e:
            logger.error("Nie można zainicjalizować repository", error=str(e))
            self._repository = None

        return self._repository

    @property
    def repository(self) -> Optional[IMetricsRepository]:
        """The active repository (resolves it on first access)."""
        return self._ensure_repository()

    def attach(self, repository: Optional[IMetricsRepository]) -> None:
        """Swap the repository on the singleton (first-class seam for tests / config changes)."""
        self._repository = repository
        self._resolved = True

    def is_enabled(self) -> bool:
        """Metrics are always active - enabled as long as the repository is available"""
        return self.repository is not None

    def log_retrieval(self, metrics: RetrievalMetrics) -> None:
        """Save retrieval metrics (via the interface!)"""
        repository = self.repository
        if repository is None:
            return

        try:
            record_id = repository.insert_retrieval_metrics(metrics)

            if record_id:
                logger.info(
                    "Zapisano metryki retrieval",
                    query=metrics.query[:50],
                    results=metrics.num_results,
                    avg_score=metrics.avg_score,
                    latency_ms=metrics.latency_ms,
                )
            else:
                logger.warning("Nie udało się zapisać metryk retrieval")

        except Exception as e:
            logger.error("Błąd zapisu metryk retrieval", error=str(e))

    def log_generation(self, metrics: GenerationMetrics, retrieval_id: Optional[int] = None) -> Optional[int]:
        """
        Save generation metrics (via the interface!).
        retrieval_id: optional link to the retrieval row (Stack B).
        Returns the id of the saved row (None on failure).
        """
        repository = self.repository
        if repository is None:
            return None

        try:
            record_id = repository.insert_generation_metrics(metrics, retrieval_id)

            if record_id:
                logger.info("Zapisano metryki generation", query=metrics.query[:50], latency_ms=metrics.latency_ms)
            else:
                logger.warning("Nie udało się zapisać metryk generation")

            return record_id

        except Exception as e:
            logger.error("Błąd zapisu metryk generation", error=str(e))
            return None

    def log_full_rag(self, metrics: FullRAGMetrics) -> None:
        """Save full RAG metrics (via the interface!)"""
        repository = self.repository
        if repository is None:
            return

        try:
            record_id = repository.insert_full_metrics(metrics)

            if record_id:
                logger.info("Zapisano metryki full RAG", total_latency_ms=metrics.total_latency_ms)
            else:
                logger.warning("Nie udało się zapisać full metrics")

        except Exception as e:
            logger.error("Błąd zapisu full metrics", error=str(e))

    def log_chunking(self, metrics: ChunkingRunMetrics) -> None:
        """Save chunking metrics (via the interface!)"""
        repository = self.repository
        if repository is None:
            return

        try:
            record_id = repository.insert_chunking_metrics(metrics)

            if record_id:
                logger.info(
                    "Zapisano metryki chunkingu",
                    experiment=metrics.experiment_id,
                    strategy=metrics.strategy,
                    source=metrics.source,
                    chunks=metrics.num_chunks,
                    total_ms=metrics.total_ms,
                )
            else:
                logger.warning("Nie udało się zapisać metryk chunkingu")

        except Exception as e:
            logger.error("Błąd zapisu metryk chunkingu", error=str(e))

    def close(self) -> None:
        """Close connections"""
        if self.repository:
            self.repository.close()


# Singleton instance (no side effects at import time - the repository
# resolves lazily on first use, see MetricsCollector._ensure_repository)
metrics_collector = MetricsCollector()


def _parse_timestamp(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO timestamp stored on a row (None when missing or invalid)."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _matches_query(r: RetrievalMetrics, query: str, now_impl: datetime) -> bool:
    """Fresh retrieval row: same agent query OR saved within the 5-minute turn window."""
    if r.query == query:
        return True
    ts = _parse_timestamp(r.timestamp)
    if ts is None:
        return False
    return (now_impl - ts).total_seconds() < 300


def log_full_rag_for_turn(
    query: str,
    answer: str,
    context_chars: Optional[int],
    total_latency_ms: Optional[int],
    *,
    now: datetime | None = None,
) -> None:
    """
    Complete saving of the RAG turn's metrics:
    1. finds the freshest retrieval row for the same query
       (saved by the MCP server in the rag feature),
    2. saves generation - with a retrieval_id link if the row exists,
    3. if a retrieval row exists: inserts rag_full_metrics with links to both.

    No retrieval row (question without the DB) => generation only, no full.
    Best-effort: silently skipped if the repository is missing, never breaks the app.

    ``now`` is injectable (Clock port / a datetime from tests) so the 5-minute
    window match and the generated timestamp stay deterministic.
    """
    if not metrics_collector.is_enabled():
        return

    # "now" comes from the Clock port (injectable for tests), never the wall clock.
    now_impl = now if now is not None else get_clock().now()

    try:
        row: Optional[RetrievalMetrics] = None
        repository = metrics_collector.repository
        if repository is not None:
            try:
                # NOTE: the query in the retrieval row is the AGENT's query (the LLM
                # rewrites it for the tool), not the user's literal question -
                # so matching by text rarely hit. Instead:
                # the freshest retrieval row from a 5-minute window (the turn ended
                # just now) + a fallback to exact matching.
                rows = repository.get_retrieval_metrics(limit=20)
                row = next((r for r in rows if _matches_query(r, query, now_impl)), None)
            except Exception as e:
                logger.debug("Odczyt retrieval metrics nieudany", error=str(e))

        retrieval_id = row.id if row is not None else None

        # 2) generation (with a retrieval link, if one exists)
        generation = GenerationMetrics(
            query=query,
            answer=answer,
            context_length=context_chars,
            latency_ms=total_latency_ms,
            timestamp=now_impl.isoformat(),
        )
        generation_id = metrics_collector.log_generation(generation, retrieval_id)

        # 3) full metrics - only if the turn queried the database
        if row is None:
            logger.debug("Brak wiersza retrieval - pomijam full metrics", query=query)
            return

        full = FullRAGMetrics(
            retrieval=row,
            retrieval_id=retrieval_id,
            generation=generation,
            generation_id=generation_id,
            total_latency_ms=total_latency_ms,
        )
        metrics_collector.log_full_rag(full)

    except Exception as e:
        logger.error("Błąd zapisu metryk tury RAG", error=str(e))
