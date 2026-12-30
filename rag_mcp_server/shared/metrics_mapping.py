"""Shared: storage-row -> typed metrics DTO mappers.

Both metrics stores (Postgres, JSONL file) first parse their raw storage into
dicts; this module is the single place that turns those rows into the typed
``schemas.metrics`` dataclasses, so features and tests never see raw dicts.

Rows differ by store: Postgres yields ``datetime`` for timestamp columns and
JSON for list/column values; the file store yields ISO strings and JSON lists.
The helpers below normalise both shapes into the DTO fields.
"""

import json
from collections.abc import Mapping
from datetime import datetime

from rag_mcp_server.schemas.metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    GenerationMetrics,
    RetrievalMetrics,
)


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _opt_int(value: object) -> int | None:
    # bool is an int subclass in Python -- exclude it explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _opt_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _opt_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _timestamp(value: object) -> str | None:
    """Normalise a stored timestamp (Postgres datetime or ISO string) to an ISO string."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        return value
    return None


def _opt_list_float(value: object) -> list[float]:
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return []


def _opt_list_str(value: object) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return None


def _opt_metadata(value: object) -> dict[str, object] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def retrieval_metrics_from_row(row: Mapping[str, object]) -> RetrievalMetrics:
    """Map a retrieval-metrics storage row into a typed DTO."""
    return RetrievalMetrics(
        query=_opt_str(row.get("query")) or "",
        collection_name=_opt_str(row.get("collection_name")) or "",
        num_results=_opt_int(row.get("num_results")) or 0,
        top_scores=_opt_list_float(row.get("top_scores")),
        avg_score=_opt_float(row.get("avg_score")) or 0.0,
        latency_ms=_opt_int(row.get("latency_ms")) or 0,
        timestamp=_timestamp(row.get("timestamp")) or "",
        id=_opt_int(row.get("id")),
        embedding_latency_ms=_opt_int(row.get("embedding_latency_ms")),
        search_latency_ms=_opt_int(row.get("search_latency_ms")),
        strategy=_opt_str(row.get("strategy")) or "dense",
        retrieved_ids=_opt_list_str(row.get("retrieved_ids")),
    )


def generation_metrics_from_row(row: Mapping[str, object]) -> GenerationMetrics:
    """Map a generation-metrics storage row into a typed DTO."""
    return GenerationMetrics(
        query=_opt_str(row.get("query")) or "",
        answer=_opt_str(row.get("answer")) or "",
        context_length=_opt_int(row.get("context_length")),
        tokens_used=_opt_int(row.get("tokens_used")),
        latency_ms=_opt_int(row.get("latency_ms")),
        cost=_opt_float(row.get("cost")),
        timestamp=_timestamp(row.get("timestamp")),
    )


def cost_metrics_from_row(row: Mapping[str, object]) -> CostMetrics:
    """Map a cost-metrics storage row into a typed DTO."""
    return CostMetrics(
        model=_opt_str(row.get("model")) or "unknown",
        section=_opt_str(row.get("section")) or "",
        input_tokens=_opt_int(row.get("input_tokens")) or 0,
        output_tokens=_opt_int(row.get("output_tokens")) or 0,
        total_tokens=_opt_int(row.get("total_tokens")) or 0,
        timestamp=_timestamp(row.get("timestamp")) or "",
        cost_input=_opt_float(row.get("cost_input")),
        cost_output=_opt_float(row.get("cost_output")),
        cost_total=_opt_float(row.get("cost_total")),
        provider=_opt_str(row.get("provider")),
        metadata=_opt_metadata(row.get("metadata")),
    )


def chunking_metrics_from_row(row: Mapping[str, object]) -> ChunkingRunMetrics:
    """Map a chunking-run-metrics storage row into a typed DTO."""
    return ChunkingRunMetrics(
        experiment_id=_opt_str(row.get("experiment_id")) or "",
        strategy=_opt_str(row.get("strategy")) or "",
        source=_opt_str(row.get("source")) or "",
        num_chunks=_opt_int(row.get("num_chunks")) or 0,
        timestamp=_timestamp(row.get("timestamp")) or "",
        category=_opt_str(row.get("category")),
        chunk_size=_opt_int(row.get("chunk_size")),
        chunk_overlap=_opt_int(row.get("chunk_overlap")),
        batch_size=_opt_int(row.get("batch_size")),
        force_refresh=_opt_bool(row.get("force_refresh")),
        embedding_model=_opt_str(row.get("embedding_model")),
        llm_model=_opt_str(row.get("llm_model")),
        python_version=_opt_str(row.get("python_version")),
        avg_chunk_len=_opt_float(row.get("avg_chunk_len")),
        max_chunk_len=_opt_int(row.get("max_chunk_len")),
        std_chunk_len=_opt_float(row.get("std_chunk_len")),
        empty_chunks=_opt_int(row.get("empty_chunks")),
        too_short_chunks=_opt_int(row.get("too_short_chunks")),
        over_limit_chunks=_opt_int(row.get("over_limit_chunks")),
        over_limit_ratio=_opt_float(row.get("over_limit_ratio")),
        coverage=_opt_float(row.get("coverage")),
        coherence=_opt_float(row.get("coherence")),
        embedding_http_requests=_opt_int(row.get("embedding_http_requests")),
        texts_embedded=_opt_int(row.get("texts_embedded")),
        llm_calls=_opt_int(row.get("llm_calls")),
        fallbacks=_opt_int(row.get("fallbacks")),
        chunking_ms=_opt_float(row.get("chunking_ms")),
        embedding_ms=_opt_float(row.get("embedding_ms")),
        storage_ms=_opt_float(row.get("storage_ms")),
        total_ms=_opt_float(row.get("total_ms")),
    )
