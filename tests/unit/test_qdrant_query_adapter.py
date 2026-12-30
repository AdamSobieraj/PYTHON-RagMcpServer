"""Unit tests: adapters.qdrant.query (QdrantQueryEngine, fake client)."""

import json
import unittest
from typing import Any, cast

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import SparseVector

from rag_mcp_server.adapters.qdrant.query import QdrantQueryEngine
from rag_mcp_server.domain.errors import DomainError, NotFoundError, TransientError
from rag_mcp_server.domain.retrieval import RetrievalRequest


class _Params:
    def __init__(self, vectors: Any, sparse_vectors: Any) -> None:
        self.vectors = vectors
        self.sparse_vectors = sparse_vectors


class _Config:
    def __init__(self, params: _Params) -> None:
        self.params = params


class _Info:
    def __init__(self, params: _Params) -> None:
        self.config = _Config(params)


class _Point:
    def __init__(self, point_id: Any, score: float, payload: dict[str, Any]) -> None:
        self.id = point_id
        self.score = score
        self.payload = payload


class _QueryResponse:
    def __init__(self, points: list[_Point]) -> None:
        self.points = points


class FakeQdrantClient:
    def __init__(
        self,
        *,
        info: _Info | None = None,
        points: list[_Point] | None = None,
        get_error: BaseException | None = None,
        query_error: BaseException | None = None,
    ) -> None:
        self._info = info
        self._points = points or []
        self._get_error = get_error
        self._query_error = query_error
        self.last_query_kwargs: dict[str, Any] = {}
        self.query_call_count = 0

    def get_collection(self, _name: str) -> Any:
        if self._get_error is not None:
            raise self._get_error
        return self._info

    def query_points(self, **kwargs: Any) -> Any:
        self.query_call_count += 1
        self.last_query_kwargs = kwargs
        if self._query_error is not None:
            raise self._query_error
        return _QueryResponse(self._points)


def _make_engine(client: FakeQdrantClient) -> QdrantQueryEngine:
    return QdrantQueryEngine(url="http://localhost:6333", client=cast("QdrantClient", client))


def _info_named_dense(has_sparse: bool = False) -> _Info:
    sparse = {"sparse": {"size": 768}} if has_sparse else None
    return _Info(_Params(vectors={"dense": {"size": 768}, "other": {"size": 8}}, sparse_vectors=sparse))


def _info_old_schema() -> _Info:
    return _Info(_Params(vectors={"size": 768}, sparse_vectors=None))


def _not_found(
    status_code: int = 404, reason: str = "Not Found", error: str = "collection missing"
) -> UnexpectedResponse:
    content = json.dumps({"status": {"error": error}}).encode()
    return UnexpectedResponse(status_code=status_code, reason_phrase=reason, content=content, headers=httpx.Headers())


class CollectionSchemaResolutionTests(unittest.TestCase):
    def test_named_dense_schema_with_sparse(self) -> None:
        engine = _make_engine(FakeQdrantClient(info=_info_named_dense(has_sparse=True)))
        schema = engine.collection_schema("coll")
        self.assertEqual(schema.dense_vector, "dense")
        self.assertTrue(schema.has_sparse)

    def test_named_dense_schema_without_sparse(self) -> None:
        engine = _make_engine(FakeQdrantClient(info=_info_named_dense(has_sparse=False)))
        schema = engine.collection_schema("coll")
        self.assertEqual(schema.dense_vector, "dense")
        self.assertFalse(schema.has_sparse)

    def test_old_single_vector_schema(self) -> None:
        engine = _make_engine(FakeQdrantClient(info=_info_old_schema()))
        schema = engine.collection_schema("coll")
        self.assertIsNone(schema.dense_vector)
        self.assertFalse(schema.has_sparse)


class QueryExecutionTests(unittest.TestCase):
    def test_dense_plain_query_omits_using(self) -> None:
        points = [_Point(1, 0.9, {"phrase": "hello"})]
        client = FakeQdrantClient(points=points)
        engine = _make_engine(client)
        request = RetrievalRequest(collection_name="coll", vector=[0.1, 0.2], limit=5)

        result = engine.query(request)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].id, "1")
        self.assertAlmostEqual(result[0].score, 0.9)
        self.assertEqual(result[0].payload, {"phrase": "hello"})
        self.assertNotIn("using", client.last_query_kwargs)
        self.assertNotIn("prefetch", client.last_query_kwargs)
        self.assertEqual(client.last_query_kwargs["limit"], 5)
        self.assertTrue(client.last_query_kwargs["with_payload"])

    def test_dense_named_query_passes_using(self) -> None:
        client = FakeQdrantClient(points=[_Point(2, 0.5, {})])
        engine = _make_engine(client)
        request = RetrievalRequest(collection_name="coll", vector=[0.1], limit=3, using_dense_vector="dense")
        engine.query(request)
        self.assertEqual(client.last_query_kwargs["using"], "dense")
        self.assertNotIn("prefetch", client.last_query_kwargs)

    def test_hybrid_query_builds_two_prefetches_and_rrf_fusion(self) -> None:
        client = FakeQdrantClient(points=[])
        engine = _make_engine(client)
        request = RetrievalRequest(
            collection_name="coll",
            vector=[0.1, 0.2],
            limit=10,
            using_dense_vector="dense",
            hybrid=True,
            sparse_indices=(1, 2),
            sparse_values=(0.5, 0.7),
            prefetch_limit=20,
        )
        engine.query(request)

        kwargs = client.last_query_kwargs
        prefetch = kwargs["prefetch"]
        self.assertEqual(len(prefetch), 2)
        # dense leg
        self.assertEqual(prefetch[0].using, "dense")
        self.assertEqual(prefetch[0].limit, 20)
        # sparse leg
        self.assertEqual(prefetch[1].using, "sparse")
        sparse_vector = cast(SparseVector, prefetch[1].query)
        self.assertEqual(sparse_vector.indices, [1, 2])
        self.assertEqual(sparse_vector.values, [0.5, 0.7])
        # RRF fusion
        self.assertEqual(kwargs["query"].fusion.value, "rrf")
        self.assertEqual(kwargs["limit"], 10)

    def test_empty_result_returns_empty_list(self) -> None:
        engine = _make_engine(FakeQdrantClient(points=[]))
        result = engine.query(RetrievalRequest(collection_name="c", vector=[1.0], limit=1))
        self.assertEqual(result, [])


class ErrorTranslationTests(unittest.TestCase):
    def test_collection_not_found_maps_to_not_found_error(self) -> None:
        engine = _make_engine(FakeQdrantClient(get_error=_not_found(status_code=404, error="Not found: coll missing")))
        with self.assertRaises(NotFoundError) as ctx:
            engine.collection_schema("coll")
        self.assertIn("coll missing", str(ctx.exception))

    def test_query_not_found_maps_to_not_found_error(self) -> None:
        engine = _make_engine(FakeQdrantClient(query_error=_not_found(status_code=404, error="collection gone")))
        with self.assertRaises(NotFoundError):
            engine.query(RetrievalRequest(collection_name="coll", vector=[1.0], limit=1))

    def test_http_connection_error_maps_to_transient_error(self) -> None:
        engine = _make_engine(FakeQdrantClient(query_error=httpx.ConnectError("refused")))
        with self.assertRaises(TransientError):
            engine.query(RetrievalRequest(collection_name="coll", vector=[1.0], limit=1))

    def test_unexpected_status_maps_to_domain_error(self) -> None:
        engine = _make_engine(FakeQdrantClient(query_error=_not_found(status_code=500, reason="Server Error")))
        with self.assertRaises(DomainError):
            engine.query(RetrievalRequest(collection_name="coll", vector=[1.0], limit=1))

    def test_translated_error_is_reraised_from_original(self) -> None:
        original = httpx.ConnectError("refused")
        engine = _make_engine(FakeQdrantClient(query_error=original))
        with self.assertRaises(TransientError) as ctx:
            engine.query(RetrievalRequest(collection_name="coll", vector=[1.0], limit=1))
        self.assertIsNotNone(ctx.exception.__cause__)
        self.assertIs(ctx.exception.__cause__, original)


if __name__ == "__main__":
    unittest.main()
