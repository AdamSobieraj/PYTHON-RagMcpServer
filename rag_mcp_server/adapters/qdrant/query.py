"""Adapter: Qdrant retrieval engine (query side of the vector store).

The only runtime place (besides the ingestion store) that talks to the
qdrant-client SDK. Vendor exceptions are translated into domain errors at
this boundary (CLAUDE.md); the ``RetrievalEngine`` port contract is
implemented structurally.
"""

from __future__ import annotations

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from rag_mcp_server.domain.errors import (
    ConflictError,
    DomainError,
    NotFoundError,
    TransientError,
    UnauthorizedError,
    ValidationError,
)
from rag_mcp_server.domain.retrieval import CollectionSchema, RetrievalRequest, ScoredChunk


def _qdrant_detail(exc: UnexpectedResponse) -> str:
    """Human-readable detail from a Qdrant error response."""
    detail = f"HTTP {exc.status_code} {exc.reason_phrase}".strip()
    try:
        payload = exc.structured()
        if isinstance(payload, dict):
            status = payload.get("status")
            if isinstance(status, dict) and status.get("error"):
                detail = f"{detail}: {status['error']}"
    except Exception:  # non-JSON body -- keep the base detail
        pass
    return detail


def _translate_qdrant_error(exc: BaseException) -> DomainError:
    """Translate a qdrant-client failure into a domain error."""
    if isinstance(exc, UnexpectedResponse):
        status = exc.status_code
        detail = _qdrant_detail(exc)
        if status in (401, 403):
            return UnauthorizedError(detail)
        if status == 404:
            return NotFoundError(f"Kolekcja nie istnieje lub zasób nie został znaleziony. {detail}")
        if status == 409:
            return ConflictError(detail)
        if status is None or status in (408, 429) or status >= 500:
            return TransientError(detail)
        return ValidationError(detail)

    if isinstance(exc, httpx.HTTPError):
        return TransientError(f"Problem z połączeniem z Qdrant: {exc}")

    return DomainError(f"Nieoczekiwany błąd Qdrant: {exc}")


class QdrantQueryEngine:
    """Qdrant implementation of the ``RetrievalEngine`` port."""

    def __init__(self, url: str, api_key: str | None = None, client: QdrantClient | None = None) -> None:
        # ``client`` is injectable for tests (a fake implementing
        # get_collection / query_points); in production it is None.
        self._client = client if client is not None else QdrantClient(url=url, api_key=api_key)

    def collection_schema(self, collection_name: str) -> CollectionSchema:
        """Resolve dense/sparse schema; errors are translated, not swallowed."""
        try:
            info = self._client.get_collection(collection_name)
        except Exception as exc:
            raise _translate_qdrant_error(exc) from exc

        vectors = info.config.params.vectors
        dense_name = "dense" if isinstance(vectors, dict) and "dense" in vectors else None
        sparse_config = info.config.params.sparse_vectors
        has_sparse = sparse_config is not None and "sparse" in sparse_config
        return CollectionSchema(dense_vector=dense_name, has_sparse=has_sparse)

    def query(self, request: RetrievalRequest) -> list[ScoredChunk]:
        """Execute a dense or hybrid (two prefetches + RRF) query."""
        try:
            if request.hybrid:
                from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

                if request.using_dense_vector is not None:
                    dense_prefetch = Prefetch(
                        query=request.vector,
                        using=request.using_dense_vector,
                        limit=request.prefetch_limit,
                    )
                else:
                    dense_prefetch = Prefetch(query=request.vector, limit=request.prefetch_limit)

                response = self._client.query_points(
                    collection_name=request.collection_name,
                    prefetch=[
                        dense_prefetch,
                        Prefetch(
                            query=SparseVector(
                                indices=list(request.sparse_indices),
                                values=list(request.sparse_values),
                            ),
                            using="sparse",
                            limit=request.prefetch_limit,
                        ),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=request.limit,
                    with_payload=True,
                )
            elif request.using_dense_vector is not None:
                response = self._client.query_points(
                    collection_name=request.collection_name,
                    query=request.vector,
                    limit=request.limit,
                    with_payload=True,
                    using=request.using_dense_vector,
                )
            else:
                response = self._client.query_points(
                    collection_name=request.collection_name,
                    query=request.vector,
                    limit=request.limit,
                    with_payload=True,
                )
        except Exception as exc:
            raise _translate_qdrant_error(exc) from exc

        return [
            ScoredChunk(
                id=str(point.id),
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in response.points
        ]
