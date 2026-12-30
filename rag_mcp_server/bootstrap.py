"""Composition root: choose concrete adapters based on configuration.

This is the ONLY place where concrete implementations are selected
(storage backend by configuration, singleton accessors). Features and
app code use the accessors below and never construct adapters
themselves.

Adapters are imported lazily so that optional backends (e.g. psycopg2
for the postgres metrics store) are required only when selected.
"""

from typing import Optional

import structlog

from rag_mcp_server.config import get_profiled_config, get_settings
from rag_mcp_server.ports.clock import Clock
from rag_mcp_server.ports.documents import S3DocumentService
from rag_mcp_server.ports.embeddings import Embeddings
from rag_mcp_server.ports.metrics import IMetricsRepository
from rag_mcp_server.ports.retrieval import RetrievalEngine

logger = structlog.get_logger()

_repository: Optional[IMetricsRepository] = None

# RAG resources (lazy singletons, created on first use -- see the accessors).
_embedder: Optional[Embeddings] = None
_query_engine: Optional[RetrievalEngine] = None
_s3_document_service: Optional[S3DocumentService] = None
_clock: Optional[Clock] = None


def create_metrics_repository(
    storage_type: Optional[str] = None,
    file_path: Optional[str] = None,
) -> IMetricsRepository:
    """
    Create a metrics repository based on the storage type.

    Supported types:
    - postgres: PostgreSQL
    - file: JSONL file storage
    - (extensible: mysql, mongodb, redis, etc.)

    Raises:
        ValueError: If the storage type is unknown
    """
    if storage_type is None:
        storage_type = get_profiled_config().get_str("metrics.storage", "file").lower()

    logger.info("Creating metrics repository", storage_type=storage_type)

    if storage_type == "postgres":
        from rag_mcp_server.adapters.db.metrics_postgres import PostgresMetricsRepository

        return PostgresMetricsRepository()

    if storage_type == "file":
        from rag_mcp_server.adapters.file.metrics_jsonl import FileMetricsRepository

        if file_path is None:
            file_path = get_profiled_config().get_str("metrics.file_path", "rag_metrics.jsonl")
        return FileMetricsRepository(file_path, clock=get_clock())

    raise ValueError(f"Unknown storage type: {storage_type}. Supported: postgres, file")


def get_repository(storage_type: Optional[str] = None) -> IMetricsRepository:
    """
    Get the singleton metrics repository instance.

    On the first call it creates the instance, later calls return the same one.
    """
    global _repository
    if _repository is None:
        _repository = create_metrics_repository(storage_type)
    return _repository


def set_repository(repository: IMetricsRepository) -> None:
    """Install a provider override.

    The composition root's first-class way to swap the adapter (e.g. a fake in tests).
    """
    global _repository
    _repository = repository


def reset_repository() -> None:
    """Force a singleton reset (useful in tests)."""
    global _repository
    if _repository is not None:
        _repository.close()
    _repository = None


# ==============================================================================
# RAG resources: embedder, query engine, S3 document service
# ==============================================================================
# The ONLY place where these concrete adapters are constructed. Configuration
# comes from the validated settings (env layer); features use the ports.


def create_embedder() -> Embeddings:
    """Build the embeddings adapter from the validated settings."""
    from rag_mcp_server.adapters.http.embeddings import LocalEmbeddingClient

    settings = get_settings()
    trust_env: Optional[bool] = None
    if settings.trust_env_false:
        trust_env = False
    if settings.trust_env_true:
        trust_env = True

    return LocalEmbeddingClient(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
        max_retries=settings.embedding_max_retries,
        base_delay=settings.embedding_delay,
        timeout=settings.embedding_timeout,
        append_eos=settings.embedding_append_eos,
        eos_token=settings.embedding_eos_token,
        ssl_verify=settings.ssl_verify,
        trust_env=trust_env,
        clock=get_clock(),
    )


def set_embedder(embedder: Embeddings) -> None:
    """Install a provider override (e.g. a fake in tests)."""
    global _embedder
    _embedder = embedder


def get_embedder() -> Embeddings:
    """Get the singleton embeddings adapter (created on first call)."""
    global _embedder
    if _embedder is None:
        logger.info("Initializing LocalEmbeddingClient")
        _embedder = create_embedder()
    return _embedder


def create_query_engine() -> RetrievalEngine:
    """Build the Qdrant query-engine adapter from the validated settings."""
    from rag_mcp_server.adapters.qdrant.query import QdrantQueryEngine

    settings = get_settings()
    logger.info("Connecting to Qdrant", url=settings.qdrant_url)
    return QdrantQueryEngine(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def set_query_engine(engine: RetrievalEngine) -> None:
    """Install a provider override (e.g. a fake in tests)."""
    global _query_engine
    _query_engine = engine


def get_query_engine() -> RetrievalEngine:
    """Get the singleton retrieval engine (created on first call)."""
    global _query_engine
    if _query_engine is None:
        _query_engine = create_query_engine()
    return _query_engine


def create_s3_document_service() -> S3DocumentService:
    """Build the S3 document adapter from the validated settings."""
    from rag_mcp_server.adapters.s3.documents import DataLoaderS3Service

    settings = get_settings()
    return DataLoaderS3Service(
        aws_key=settings.s3_akid,
        aws_secret=settings.s3_sk,
        region=settings.s3_region,
        endpoint=settings.s3_endpoint,
        ssl_verify=settings.s3_ssl_verify,
        ca_bundle=settings.s3_ca_bundle,
    )


def set_s3_document_service(service: S3DocumentService) -> None:
    """Install a provider override (e.g. a fake in tests)."""
    global _s3_document_service
    _s3_document_service = service


def get_s3_document_service() -> S3DocumentService:
    """Get the singleton S3 document service (created on first call)."""
    global _s3_document_service
    if _s3_document_service is None:
        _s3_document_service = create_s3_document_service()
    return _s3_document_service


def set_clock(clock: Clock) -> None:
    """Install a provider override (e.g. a fake in tests)."""
    global _clock
    _clock = clock


def get_clock() -> Clock:
    """Get the singleton Clock adapter (created on first call)."""
    global _clock
    if _clock is None:
        from rag_mcp_server.adapters.clock.system import SystemClock

        _clock = SystemClock()
    return _clock


def reset_clock() -> None:
    """Reset the Clock singleton (useful in tests)."""
    global _clock
    _clock = None


def reset_rag_resources() -> None:
    """Reset the RAG singletons (useful in tests)."""
    global _embedder, _query_engine, _s3_document_service
    if _embedder is not None:
        close = getattr(_embedder, "close", None)
        if callable(close):
            close()
    _embedder = None
    _query_engine = None
    _s3_document_service = None
