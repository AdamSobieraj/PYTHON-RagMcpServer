"""Fake for the RetrievalEngine port (query side of the vector store)."""

from rag_mcp_server.domain.retrieval import CollectionSchema, RetrievalRequest, ScoredChunk

DEFAULT_SCHEMA = CollectionSchema(dense_vector="dense", has_sparse=False)


class FakeEngine:
    """Configurable per test: schema, chunks to return, optional error.

    Records the last request so tests can assert on what the feature sent.
    """

    def __init__(
        self,
        schema: CollectionSchema | None = None,
        chunks: list[ScoredChunk] | None = None,
        error: Exception | None = None,
        schema_error: Exception | None = None,
    ) -> None:
        self.schema = schema if schema is not None else DEFAULT_SCHEMA
        self.chunks = chunks if chunks is not None else []
        self.error = error
        # Optional failure of the collection schema probe (e.g. store down).
        self.schema_error = schema_error
        self.last_request: RetrievalRequest | None = None

    def collection_schema(self, collection_name: str) -> CollectionSchema:
        if self.schema_error is not None:
            raise self.schema_error
        return self.schema

    def query(self, request: RetrievalRequest) -> list[ScoredChunk]:
        self.last_request = request
        if self.error is not None:
            raise self.error
        # Emulate the real engine: the store enforces the limit at query time,
        # callers never fetch-all-then-slice.
        return self.chunks[: request.limit]
