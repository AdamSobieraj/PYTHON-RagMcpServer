"""Port: retrieval engine (query side of the vector store).

Structural contract (Protocol) -- features depend on this, never on a
vector DB SDK. The adapter (``adapters/qdrant/query.py``) translates
vendor exceptions into domain errors at this boundary.
"""

from typing import Protocol

from rag_mcp_server.domain.retrieval import CollectionSchema, RetrievalRequest, ScoredChunk


class RetrievalEngine(Protocol):
    """Query-side vector store contract."""

    def collection_schema(self, collection_name: str) -> CollectionSchema:
        """Resolve the collection schema (dense vector name, sparse flag)."""
        ...

    def query(self, request: RetrievalRequest) -> list[ScoredChunk]:
        """Execute a dense or hybrid (RRF) query and return scored chunks."""
        ...
