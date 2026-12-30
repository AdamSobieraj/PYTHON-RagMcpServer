"""Port: text embedding provider.

Defines the minimal embedding contract the application relies on
(OpenAI-compatible ``/v1/embeddings``). Replaces the langchain-core
``Embeddings`` base class so the application layer has no framework
dependency. Adapters implement this protocol.
"""

from collections.abc import Sequence
from typing import Protocol


class Embeddings(Protocol):
    """Embedding provider contract (structural typing)."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts. Order of vectors matches ``texts``."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text."""
        ...
