"""Fake for the Embeddings port: deterministic, text-dependent vectors."""

from collections.abc import Sequence


class FakeEmbedder:
    """Vectors are a pure function of (text, dimensions): same input -> same output.

    This keeps the contract tests (order, consistent dimensionality,
    determinism) meaningful without any network.
    """

    def __init__(self, dimensions: int = 3) -> None:
        self.dimensions = dimensions

    def _vector(self, text: str) -> list[float]:
        base = sum(ord(ch) for ch in text) % 97
        return [(base + index) % 100 / 100.0 for index in range(self.dimensions)]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
