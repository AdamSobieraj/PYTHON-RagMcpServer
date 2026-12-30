"""Feature: RAG retrieval service (query_knowledge_base).

Talks to the outside world exclusively through ports:

- ``Embeddings``      -- query vectorisation (adapters/http),
- ``RetrievalEngine`` -- vector search (adapters/qdrant/query.py).

The concrete adapters are selected in the composition root
(``bootstrap``); tests inject fakes. Failures surface as domain errors
(``rag_mcp_server.domain.errors``); the app layer maps them to
user-facing tool messages.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import structlog

from rag_mcp_server.bootstrap import get_clock, get_embedder, get_query_engine
from rag_mcp_server.config_loader import ProfiledConfig
from rag_mcp_server.domain.bm25 import Bm25Index, load_index
from rag_mcp_server.domain.errors import DomainError, ValidationError
from rag_mcp_server.domain.metrics import MetricsCalculator
from rag_mcp_server.domain.points import RetrievedPoint
from rag_mcp_server.domain.retrieval import CollectionSchema, RetrievalRequest, ScoredChunk
from rag_mcp_server.features.metrics.service import metrics_collector
from rag_mcp_server.ports.clock import Clock
from rag_mcp_server.ports.embeddings import Embeddings
from rag_mcp_server.ports.retrieval import RetrievalEngine
from rag_mcp_server.schemas.metrics import RetrievalMetrics

# ===== METRICS: IMPORT =====
# ===========================

logger = structlog.get_logger()
DEFAULT_VECTOR_AMOUNT_RAG = 10

# ==============================================================================
# RETRIEVAL STRATEGY: dense (pure vector) vs hybrid (dense + sparse BM25, RRF)
# ==============================================================================

DEFAULT_RETRIEVAL_STRATEGY = "dense"
DEFAULT_HYBRID_PREFETCH_LIMIT = 50

# Collection -> schema (None dense name = old schema, single unnamed vector).
# Resolved once per collection per process (schema does not change at runtime).
_SCHEMA_CACHE: dict[str, CollectionSchema] = {}


def resolve_strategy(strategy: str | None = None, *, config: ProfiledConfig | None = None) -> str:
    """
    Resolve the retrieval strategy: explicit argument takes precedence,
    then the profiled config (retrieval.strategy, overridable with
    APP__RETRIEVAL__STRATEGY), then the "dense" code default.
    """
    if strategy:
        resolved = strategy.strip().lower()
        if resolved:
            return resolved
    cfg = config if config is not None else _default_config()
    return cfg.get_str("retrieval.strategy", DEFAULT_RETRIEVAL_STRATEGY).strip().lower() or DEFAULT_RETRIEVAL_STRATEGY


def _resolve_prefetch_limit(config: ProfiledConfig | None = None) -> int:
    """How deep each hybrid leg fetches before RRF (retrieval.hybrid_prefetch_limit)."""
    cfg = config if config is not None else _default_config()
    return cfg.get_int("retrieval.hybrid_prefetch_limit", DEFAULT_HYBRID_PREFETCH_LIMIT)


def resolve_top_k(top_k: int | None = None, *, config: ProfiledConfig | None = None) -> int:
    """
    Resolve the effective retrieval limit.

    Explicit top_k takes precedence. When it is not provided, the function
    falls back to the profiled config (retrieval.default_top_k, overridable
    with APP__RETRIEVAL__DEFAULT_TOP_K) and then to the code default.
    """
    if top_k is not None:
        if top_k <= 0:
            raise ValidationError("top_k must be a positive integer when provided.")
        return top_k

    cfg = config if config is not None else _default_config()
    return cfg.get_int("retrieval.default_top_k", DEFAULT_VECTOR_AMOUNT_RAG)


def _default_config() -> ProfiledConfig:
    from rag_mcp_server.config import get_profiled_config

    return get_profiled_config()


def reset_schema_cache() -> None:
    """Clear the per-collection schema cache (useful in tests)."""
    _SCHEMA_CACHE.clear()


def _collection_schema(engine: RetrievalEngine, collection_name: str) -> CollectionSchema:
    """Read (and cache) the collection schema; degrades to the old schema.

    A missing collection still surfaces later as ``NotFoundError`` from the
    query itself -- the schema probe must not mask or crash on it.
    """
    if collection_name in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[collection_name]
    try:
        schema = engine.collection_schema(collection_name)
    except Exception as exc:
        # Transient failure (e.g. store briefly down): return the degraded
        # schema WITHOUT caching it - the next query re-probes. Caching the
        # failure would kill the hybrid leg for the whole process lifetime.
        logger.warning("Nie udało się odczytać schematu kolekcji", collection=collection_name, error=str(exc))
        return CollectionSchema(dense_vector=None, has_sparse=False)
    _SCHEMA_CACHE[collection_name] = schema
    return schema


def build_retrieval_request(
    *,
    engine: RetrievalEngine,
    collection_name: str,
    query: str,
    query_vector: list[float],
    top_k: int,
    strategy: str,
    config: ProfiledConfig | None = None,
    bm25_loader: Callable[[str], Bm25Index | None] | None = None,
) -> tuple[RetrievalRequest, str]:
    """Build the engine request and decide the strategy actually used.

    Hybrid is used only when requested AND the collection has a sparse
    vector AND the app-side BM25 index exists AND the query contains tokens
    from the index vocabulary; otherwise it falls back to dense (and reports
    the strategy actually used, which the metrics must record).

    ``bm25_loader`` is injectable (defaults to ``domain.bm25.load_index``)
    so tests can provide an in-memory index without filesystem access.
    """
    schema = _collection_schema(engine, collection_name)
    index_loader = bm25_loader or load_index

    if strategy == "hybrid" and schema.has_sparse:
        index = index_loader(collection_name)
        if index is not None:
            sparse_indices, sparse_values = index.encode_query(query)
            if sparse_indices:
                return (
                    RetrievalRequest(
                        collection_name=collection_name,
                        vector=query_vector,
                        limit=top_k,
                        using_dense_vector=schema.dense_vector,
                        hybrid=True,
                        sparse_indices=tuple(int(i) for i in sparse_indices),
                        sparse_values=tuple(float(v) for v in sparse_values),
                        prefetch_limit=_resolve_prefetch_limit(config),
                    ),
                    "hybrid",
                )

        if index is None:
            logger.warning(
                "Hybryda: brak indeksu BM25 -- używam czystego wyszukiwania wektorowego",
                collection=collection_name,
            )
        else:
            logger.warning(
                "Hybryda: zapytanie nie zawiera tokenów ze słownika BM25 -- używam czystego wyszukiwania wektorowego"
            )

    return (
        RetrievalRequest(
            collection_name=collection_name,
            vector=query_vector,
            limit=top_k,
            using_dense_vector=schema.dense_vector,
        ),
        "dense",
    )


def _measure_embedding_time(embedder: Embeddings, query: str, clock: Clock | None = None) -> tuple[list[float], int]:
    """Generate the query embedding with time measurement (via the Clock port)."""
    clock_impl = clock if clock is not None else get_clock()
    start_time = clock_impl.monotonic()
    query_vector = embedder.embed_query(query)
    latency_ms = MetricsCalculator.calculate_latency_ms(start_time, clock_impl.monotonic())
    return query_vector, latency_ms


def _format_search_results(points: Sequence[ScoredChunk]) -> str:
    """
    Format search results into readable text

    Args:
        points: List of scored chunks from the retrieval engine

    Returns:
        str: Formatted output
    """
    formatted_output = []

    for i, point in enumerate(points, 1):
        payload = point.payload

        # Extract fields from the payload
        content = payload.get("phrase") or payload.get("text") or "[BRAK TREŚCI]"
        title = payload.get("title", "Bez tytułu")
        source_path = payload.get("source", "Nieznane źródło")
        url = payload.get("url", "-")
        domain = payload.get("domain", "ogólna")
        extension = payload.get("extension", "")
        meta_id = payload.get("phrase_metadata_id", "brak-id")

        tags_list = payload.get("tags", [])
        tags_str = ", ".join(tags_list) if isinstance(tags_list, list) else str(tags_list)

        page = payload.get("page_number")
        page_info = f", Strona: {page}" if page else ""

        entry = (
            f"--- DOKUMENT {i} (Relewancja: {point.score:.4f}) ---\n"
            f"Tytuł: {title}\n"
            f"Źródło (plik): {source_path}{page_info}\n"
            f"URL: {url}\n"
            f"Domena: {domain}\n"
            f"Typ: {extension}\n"
            f"Tagi: {tags_str}\n"
            f"ID Fragmentu: {meta_id}\n"
            f"Treść:\n{content.strip()}"
        )
        formatted_output.append(entry)

    return "\n\n".join(formatted_output)


# ==============================================================================
# MAIN RAG FUNCTION WITH METRICS
# ==============================================================================


def run_generic_rag_with_metrics(
    query: str,
    collection_name: str,
    top_k: int | None = None,
    strategy: str | None = None,
    *,
    engine: RetrievalEngine | None = None,
    embedder: Embeddings | None = None,
    clock: Clock | None = None,
) -> tuple[str, RetrievalMetrics | None]:
    """
    RAG with full retrieval metrics (if enabled).

    Args:
        query: User question
        collection_name: Collection name in Qdrant
        top_k: optional retrieval limit (see resolve_top_k)
        strategy: "dense" or "hybrid"; when omitted, the profiled config
                  (retrieval.strategy) is used (default "dense")
        engine: retrieval engine port (defaults to the composition-root
                singleton; inject a fake in tests)
        embedder: embeddings port (defaults to the composition-root
                  singleton; inject a fake in tests)
        clock: Clock port (defaults to the composition-root singleton);
               all durations and timestamps are derived from it, so tests
               can use a fake clock

    Returns:
        tuple: (formatted_output, retrieval_metrics)
               Metrics is None when the metrics repository is unavailable.

    Raises:
        DomainError (and its subclasses): retrieval/validation failures.
            The app layer translates them into user-facing tool messages.
    """
    clock_impl = clock if clock is not None else get_clock()

    # Start timer for the whole process (monotonic -- immune to wall-clock jumps)
    total_start = clock_impl.monotonic()

    top_k = resolve_top_k(top_k)
    strategy = resolve_strategy(strategy)

    def _record_error_metrics() -> RetrievalMetrics | None:
        if not metrics_collector.is_enabled():
            return None
        error_metrics = MetricsCalculator.create_error_metrics(
            query=query,
            collection_name=collection_name,
            latency_ms=MetricsCalculator.calculate_latency_ms(total_start, clock_impl.monotonic()),
            strategy=strategy,
            now=clock_impl.now(),
        )
        metrics_collector.log_retrieval(error_metrics)
        return error_metrics

    try:
        query_engine = engine or get_query_engine()
        query_embedder = embedder or get_embedder()

        logger.info("Szukam w kolekcji", query=query, collection=collection_name, strategy=strategy)

        # STEP 1: Generate the query vector (with time measurement)
        query_vector, embedding_latency = _measure_embedding_time(query_embedder, query, clock_impl)

        # STEP 2: Build the request (hybrid/dense decision) and search.
        # The strategy actually used may differ from the requested one
        # (hybrid falls back to dense when the BM25 index is missing) --
        # the metrics must record the strategy that ran, not the request.
        request, strategy_used = build_retrieval_request(
            engine=query_engine,
            collection_name=collection_name,
            query=query,
            query_vector=query_vector,
            top_k=top_k,
            strategy=strategy,
        )

        search_start = clock_impl.monotonic()
        chunks = query_engine.query(request)
        search_latency = MetricsCalculator.calculate_latency_ms(search_start, clock_impl.monotonic())

        # STEP 3: Handle empty results
        if not chunks:
            no_results_msg = "Nie znaleziono relewantnych dokumentów w bazie"
            total_latency = MetricsCalculator.calculate_latency_ms(total_start, clock_impl.monotonic())

            empty_metrics = None
            if metrics_collector.is_enabled():
                empty_metrics = MetricsCalculator.create_retrieval_metrics(
                    query=query,
                    collection_name=collection_name,
                    points=None,
                    total_latency_ms=total_latency,
                    embedding_latency_ms=embedding_latency,
                    search_latency_ms=search_latency,
                    strategy=strategy_used,
                    now=clock_impl.now(),
                )
                metrics_collector.log_retrieval(empty_metrics)

            return no_results_msg, empty_metrics

        # STEP 4: Format the results
        formatted_output = _format_search_results(chunks)

        # STEP 5: Create metrics (only if enabled)
        total_latency = MetricsCalculator.calculate_latency_ms(total_start, clock_impl.monotonic())

        metrics = None
        if metrics_collector.is_enabled():
            metrics = MetricsCalculator.create_retrieval_metrics(
                query=query,
                collection_name=collection_name,
                points=[RetrievedPoint(id=chunk.id, score=chunk.score) for chunk in chunks],
                total_latency_ms=total_latency,
                embedding_latency_ms=embedding_latency,
                search_latency_ms=search_latency,
                strategy=strategy_used,
                now=clock_impl.now(),
            )
            metrics_collector.log_retrieval(metrics)

        return formatted_output, metrics

    except DomainError as exc:
        logger.error("Błąd RAG", error=str(exc))
        _record_error_metrics()
        raise
    except Exception as exc:
        logger.error("Błąd RAG (niespodziewany)", error=str(exc))
        _record_error_metrics()
        raise DomainError(f"Błąd podczas przeszukiwania bazy wiedzy: {exc}") from exc


# ==============================================================================
# BACKWARD COMPATIBILITY: Old function without metrics
# ==============================================================================


def run_generic_rag(
    query: str,
    collection_name: str,
    top_k: int | None = None,
    strategy: str | None = None,
) -> str:
    """
    Original function without metrics (for backward compatibility).

    Internally uses run_generic_rag_with_metrics but returns only the result.
    Metrics are still collected in the background (if enabled).
    """
    result, _ = run_generic_rag_with_metrics(
        query,
        collection_name,
        top_k=top_k,
        strategy=strategy,
    )
    return result
