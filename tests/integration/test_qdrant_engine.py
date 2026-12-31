"""Docker tier (Testcontainers): the RetrievalEngine contract over real Qdrant.

CLAUDE.md: a fake cannot faithfully reproduce real vector search (HNSW
ranking, schema introspection, vendor error codes) — that behavior belongs to
the container tier. Skipped when Docker is unavailable.
"""

from __future__ import annotations

import unittest

import pytest
from qdrant_client import QdrantClient

from rag_mcp_server.adapters.qdrant.query import QdrantQueryEngine
from rag_mcp_server.domain.errors import NotFoundError
from rag_mcp_server.domain.retrieval import RetrievalRequest
from rag_mcp_server.ports.retrieval import RetrievalEngine
from tests.containers import QDRANT_IMAGE, docker_available
from tests.contracts.test_retrieval_engine_contract import _RetrievalEngineContract

pytestmark = pytest.mark.docker

COLLECTION = "contract_chunks"
REST_PORT = 6333


@unittest.skipUnless(docker_available(), "Docker unavailable (Testcontainers tier)")
class QdrantQueryEngineContractTests(unittest.TestCase, _RetrievalEngineContract):
    """The shared RetrievalEngine contract against a real Qdrant container."""

    _url: str
    _client: QdrantClient

    @classmethod
    def setUpClass(cls) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams
        from testcontainers.community.qdrant import QdrantContainer

        container = QdrantContainer(QDRANT_IMAGE)
        container.start()
        cls.addClassCleanup(container.stop)

        cls._url = f"http://localhost:{container.get_exposed_port(REST_PORT)}"
        client = QdrantClient(url=cls._url, timeout=10)
        cls._client = client

        # One collection: dense 3-dim cosine named "dense" — the contract queries
        # using using_dense_vector="dense", so the vector must carry that name.
        client.create_collection(COLLECTION, vectors_config={"dense": VectorParams(size=3, distance=Distance.COSINE)})
        client.upsert(
            COLLECTION,
            # Named vector: the collection was created with a "dense" vector,
            # so each point supplies its value under that name — `vector` takes
            # a dict here. A bare list would target a non-existent default vector.
            points=[
                PointStruct(id=1, vector={"dense": [0.9, 0.05, 0.05]}, payload={"phrase": "A"}),
                PointStruct(id=2, vector={"dense": [0.2, 0.4, 0.4]}, payload={"phrase": "B"}),
            ],
        )

    def create_engine(self) -> RetrievalEngine:
        return QdrantQueryEngine(url=self._url, client=self._client)

    @property
    def collection_name(self) -> str:
        return COLLECTION

    @property
    def query_vector(self) -> list[float]:
        # Near point 1: a correct engine must rank point 1 first.
        return [0.88, 0.07, 0.05]

    def test_nearest_point_ranks_first(self) -> None:
        chunks = self.create_engine().query(
            RetrievalRequest(collection_name=COLLECTION, vector=self.query_vector, limit=2, using_dense_vector="dense")
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].id, "1")
        self.assertEqual(chunks[1].id, "2")

    def test_missing_collection_raises_not_found(self) -> None:
        engine = self.create_engine()
        request = RetrievalRequest(collection_name="definitely_missing", vector=[1.0, 0.0, 0.0], limit=1)
        with self.assertRaises(NotFoundError):
            engine.query(request)

    def test_missing_collection_schema_raises_not_found(self) -> None:
        with self.assertRaises(NotFoundError):
            self.create_engine().collection_schema("definitely_missing")


if __name__ == "__main__":
    unittest.main()
