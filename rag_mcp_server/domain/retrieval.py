"""Domain types for retrieval queries (pure logic).

Features talk to the vector store exclusively through these value objects
and the ``RetrievalEngine`` port -- they never see vendor SDK types.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CollectionSchema:
    """Resolved schema of one collection (cached per process).

    ``dense_vector``: name of the dense vector, or ``None`` for the old
    schema (a single unnamed vector).
    """

    dense_vector: str | None
    has_sparse: bool


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """One retrieval query, fully described in domain terms."""

    collection_name: str
    vector: list[float]
    limit: int
    using_dense_vector: str | None = None
    hybrid: bool = False
    sparse_indices: tuple[int, ...] = ()
    sparse_values: tuple[float, ...] = ()
    prefetch_limit: int = 50


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """One retrieved point, mapped to domain terms by the adapter."""

    id: str
    score: float
    payload: dict[str, Any]
