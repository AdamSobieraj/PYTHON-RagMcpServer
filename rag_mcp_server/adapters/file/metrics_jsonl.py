import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import structlog

from rag_mcp_server.adapters.clock.system import SystemClock
from rag_mcp_server.ports.clock import Clock
from rag_mcp_server.ports.metrics import IMetricsRepository
from rag_mcp_server.schemas.metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)
from rag_mcp_server.shared.metrics_mapping import (
    chunking_metrics_from_row,
    cost_metrics_from_row,
    generation_metrics_from_row,
    retrieval_metrics_from_row,
)

logger = structlog.get_logger()


class FileMetricsRepository(IMetricsRepository):
    """Repository implementation for a JSONL file"""

    def __init__(self, file_path: str = "rag_metrics.jsonl", clock: Optional[Clock] = None):
        self.file_path = Path(file_path)
        # All "now" reads go through the Clock port (never datetime.now() directly).
        self._clock: Clock = clock or SystemClock()
        self._ensure_file_exists()

    def _ensure_file_exists(self) -> None:
        """Ensure the file exists"""
        if not self.file_path.exists():
            self.file_path.touch()
            logger.info("Utworzono plik metryk", path=str(self.file_path))

    def initialize_schema(self) -> bool:
        """Implementation: a file has no schema"""
        self._ensure_file_exists()
        return True

    def test_connection(self) -> bool:
        """Implementation: check whether we can write to the file"""
        try:
            self._ensure_file_exists()
            return self.file_path.exists() and self.file_path.is_file()
        except Exception as e:
            logger.error("Test file connection failed", error=str(e))
            return False

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> Optional[int]:
        """Implementation: append to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            # For a file, we return the timestamp as the "ID"
            return int(self._clock.now().timestamp() * 1000)
        except Exception as e:
            logger.error("Błąd zapisu do pliku", error=str(e))
            return None

    def insert_generation_metrics(
        self, metrics: GenerationMetrics, retrieval_id: Optional[int] = None
    ) -> Optional[int]:
        """Implementation: append generation metrics"""
        try:
            data = {**metrics.to_dict(), "retrieval_id": retrieval_id}
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(data) + "\n")
            return int(self._clock.now().timestamp() * 1000)
        except Exception as e:
            logger.error("Błąd zapisu generation metrics", error=str(e))
            return None

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> Optional[int]:
        """Implementation: append full metrics"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return int(self._clock.now().timestamp() * 1000)
        except Exception as e:
            logger.error("Błąd zapisu full metrics", error=str(e))
            return None

    def get_retrieval_metrics(
        self,
        limit: int = 100,
        collection_name: Optional[str] = None,
        hours: Optional[int] = None,
        strategy: Optional[str] = None,
    ) -> list[RetrievalMetrics]:
        """Implementation: read from the file with filtering (typed rows, newest first)"""
        metrics: list[dict[str, object]] = []

        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)

                        # The file is shared by ALL metric types - keep only
                        # retrieval rows (same rule as the other getters:
                        # "experiment_id", "context_length", "section").
                        if "num_results" not in data:
                            continue

                        # Filter by collection_name
                        if collection_name and data.get("collection_name") != collection_name:
                            continue

                        # Filter by retrieval strategy (dense/hybrid, E5)
                        if strategy and data.get("strategy") != strategy:
                            continue

                        # Filter by time. One corrupt row must not kill the
                        # whole read (parse per row, skip on error).
                        if hours:
                            try:
                                timestamp = datetime.fromisoformat(str(data.get("timestamp", "")))
                                cutoff = self._clock.now() - timedelta(hours=hours)
                                if timestamp < cutoff:
                                    continue
                            except (TypeError, ValueError):
                                logger.warning(
                                    "Zignorowano wiersz z niepoprawnym timestampem", path=str(self.file_path)
                                )
                                continue

                        metrics.append(data)

            # Sort by timestamp (DESC) and limit, then map to typed DTOs
            metrics.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
            return [retrieval_metrics_from_row(m) for m in metrics[:limit]]

        except FileNotFoundError:
            logger.warning("Plik metryk nie istnieje", path=str(self.file_path))
            return []
        except Exception as e:
            logger.error("Błąd odczytu metryk", error=str(e))
            return []

    def get_aggregated_stats(self, hours: Optional[int] = 24, collection_name: Optional[str] = None) -> MetricsStats:
        """Implementation: compute statistics from the file"""
        metrics = self.get_retrieval_metrics(
            limit=10000,  # Get all
            collection_name=collection_name,
            hours=hours,
        )

        if not metrics:
            return MetricsStats(
                total_queries=0,
                avg_latency_ms=0,
                p50_latency_ms=0,
                p95_latency_ms=0,
                p99_latency_ms=0,
                avg_score=0,
                avg_results=0,
                queries_no_results=0,
            )

        # Compute statistics (rows are typed DTOs)
        latencies = sorted(float(m.latency_ms) for m in metrics)
        scores = [m.avg_score for m in metrics]
        results = [m.num_results for m in metrics]

        def percentile(data: list[float], p: float) -> float:
            if len(data) == 1:
                return data[0]
            k = (len(data) - 1) * p
            f = int(k)
            c = int(k) + 1
            if f == c:
                return data[f]
            return data[f] * (c - k) + data[c] * (k - f)

        return MetricsStats(
            total_queries=len(metrics),
            avg_latency_ms=sum(latencies) / len(latencies),
            p50_latency_ms=percentile(latencies, 0.5),
            p95_latency_ms=percentile(latencies, 0.95),
            p99_latency_ms=percentile(latencies, 0.99),
            avg_score=sum(scores) / len(scores),
            avg_results=sum(results) / len(results),
            queries_no_results=sum(1 for r in results if r == 0),
        )

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> Optional[int]:
        """Implementation: append chunking metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return int(self._clock.now().timestamp() * 1000)
        except Exception as e:
            logger.error("Błąd zapisu metryk chunking", error=str(e))
            return None

    def get_chunking_metrics(
        self, limit: int = 100, experiment_id: Optional[str] = None, strategy: Optional[str] = None
    ) -> list[ChunkingRunMetrics]:
        """Implementation: read chunking metrics with filtering (typed rows)"""
        records: list[dict[str, object]] = []
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only production chunking records
                    # (manual rows carry the "manual" marker)
                    if "experiment_id" not in data or data.get("manual"):
                        continue
                    if experiment_id and data.get("experiment_id") != experiment_id:
                        continue
                    if strategy and data.get("strategy") != strategy:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning("Plik metryk nie istnieje", path=str(self.file_path))
            return []
        except Exception as e:
            logger.error("Błąd odczytu metryk chunking", error=str(e))
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return [chunking_metrics_from_row(r) for r in records[:limit]]

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> Optional[int]:
        """Implementation: append manual chunking metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                # "manual" marker separates manual rows from production rows
                f.write(json.dumps({**metrics.to_dict(), "manual": True}) + "\n")
            return int(self._clock.now().timestamp() * 1000)
        except Exception as e:
            logger.error("Błąd zapisu manualnych metryk chunkingu", error=str(e))
            return None

    def get_chunking_metrics_manual(
        self, limit: int = 100, experiment_id: Optional[str] = None, strategy: Optional[str] = None
    ) -> list[ChunkingRunMetrics]:
        """Implementation: read manual chunking metrics with filtering (typed rows)"""
        records: list[dict[str, object]] = []
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "experiment_id" not in data or not data.get("manual"):
                        continue
                    if experiment_id and data.get("experiment_id") != experiment_id:
                        continue
                    if strategy and data.get("strategy") != strategy:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning("Plik metryk nie istnieje", path=str(self.file_path))
            return []
        except Exception as e:
            logger.error("Błąd odczytu manualnych metryk chunkingu", error=str(e))
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return [chunking_metrics_from_row(r) for r in records[:limit]]

    def insert_cost_metrics(self, metrics: CostMetrics) -> Optional[int]:
        """Implementation: append cost metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return int(self._clock.now().timestamp() * 1000)
        except Exception as e:
            logger.error("Błąd zapisu metryk kosztów", error=str(e))
            return None

    def get_generation_metrics(self, limit: int = 100) -> list[GenerationMetrics]:
        """Implementation: read generation metrics from the JSONL file (typed rows)"""
        records: list[dict[str, object]] = []
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only generation records
                    if "context_length" not in data:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning("Plik metryk nie istnieje", path=str(self.file_path))
            return []
        except Exception as e:
            logger.error("Błąd odczytu metryk generation", error=str(e))
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return [generation_metrics_from_row(r) for r in records[:limit]]

    def get_cost_metrics(
        self, limit: int = 100, section: Optional[str] = None, model: Optional[str] = None
    ) -> list[CostMetrics]:
        """Implementation: read cost metrics with filtering (typed rows)"""
        records: list[dict[str, object]] = []
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only cost records
                    if "section" not in data:
                        continue
                    if section and data.get("section") != section:
                        continue
                    if model and data.get("model") != model:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning("Plik metryk nie istnieje", path=str(self.file_path))
            return []
        except Exception as e:
            logger.error("Błąd odczytu metryk kosztów", error=str(e))
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return [cost_metrics_from_row(r) for r in records[:limit]]

    def close(self) -> None:
        """Implementation: nothing to close for a file"""
        pass
