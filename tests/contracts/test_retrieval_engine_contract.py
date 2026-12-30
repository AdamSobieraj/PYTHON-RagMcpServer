"""RetrievalEngine contract: every implementation (fake + real Qdrant) satisfies these.

The concrete suites provide a collection with at least two points and a query
vector near one of them; the shared tests assert only what any engine behind
the port must guarantee (schema resolution, typed chunks, sorted scores,
limit). The real implementation (Qdrant) runs in the Docker tier:
``tests/integration/test_qdrant_engine.py``.
"""

import math
import unittest

from rag_mcp_server.domain.retrieval import CollectionSchema, RetrievalRequest, ScoredChunk
from rag_mcp_server.ports.retrieval import RetrievalEngine
from tests.contracts.base import _Asserts
from tests.fakes import FakeEngine

CONTRACT_COLLECTION = "contract_coll"

CHUNKS = [
    ScoredChunk(id="point-1", score=0.91, payload={"phrase": "A"}),
    ScoredChunk(id="point-2", score=0.82, payload={"phrase": "B"}),
]


class _RetrievalEngineContract(_Asserts):
    def create_engine(self) -> RetrievalEngine:
        raise NotImplementedError

    @property
    def collection_name(self) -> str:
        raise NotImplementedError

    @property
    def query_vector(self) -> list[float]:
        raise NotImplementedError

    def _request(self, limit: int) -> RetrievalRequest:
        return RetrievalRequest(
            collection_name=self.collection_name,
            vector=self.query_vector,
            limit=limit,
            using_dense_vector="dense",
        )

    def test_collection_schema_is_resolved(self) -> None:
        schema = self.create_engine().collection_schema(self.collection_name)
        self.assertIsInstance(schema, CollectionSchema)
        self.assertEqual(schema.dense_vector, "dense")
        self.assertIsInstance(schema.has_sparse, bool)

    def test_query_returns_typed_chunks_with_finite_scores(self) -> None:
        chunks = self.create_engine().query(self._request(limit=5))

        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertIsInstance(chunk, ScoredChunk)
            self.assertIsInstance(chunk.id, str)
            self.assertIsInstance(chunk.payload, dict)
            self.assertTrue(math.isfinite(chunk.score))

    def test_query_results_are_sorted_by_relevance(self) -> None:
        chunks = self.create_engine().query(self._request(limit=5))
        scores = [chunk.score for chunk in chunks]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_query_respects_limit(self) -> None:
        chunks = self.create_engine().query(self._request(limit=1))
        self.assertLessEqual(len(chunks), 1)


class FakeEngineContractTests(unittest.TestCase, _RetrievalEngineContract):
    """The shared contract against the in-memory fake."""

    def create_engine(self) -> RetrievalEngine:
        return FakeEngine(chunks=CHUNKS)

    @property
    def collection_name(self) -> str:
        return CONTRACT_COLLECTION

    @property
    def query_vector(self) -> list[float]:
        # The fake ignores the vector; the value only exercises the typed path.
        return [0.9, 0.05, 0.05]


if __name__ == "__main__":
    unittest.main()
