"""Port: vector database store.

Structural contract for the Qdrant-backed store used by the ingestion
pipeline (adapters/qdrant). Swapping the vector database means a new
adapter implementing this protocol + a config value.
"""

from typing import Any, Protocol


class VectorStore(Protocol):
    """Vector store contract (structural typing)."""

    def dense_vector_name(self) -> str | None:
        """Name of the dense vector, or None for the old unnamed schema."""
        ...

    def count(self) -> int:
        """Number of points in the collection."""
        ...

    def insert_batch(self, items: list[dict[str, Any]]) -> None:
        """Upsert a batch of {text, vector, metadata, sparse?} items."""
        ...

    def search(self, query_vector: list[float], limit: int = 5) -> list[dict[str, Any]]:
        """Similarity search; returns rows with text/metadata/score."""
        ...
