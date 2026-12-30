"""Unit tests: features.rag.service.build_retrieval_request (hybrid/dense decision)."""

import unittest

from rag_mcp_server.domain.bm25 import Bm25Index
from rag_mcp_server.domain.retrieval import CollectionSchema
from rag_mcp_server.features.rag.service import build_retrieval_request, reset_schema_cache
from tests.fakes import FakeEngine

QUERY_VECTOR = [0.1, 0.2, 0.3]


class BuildRetrievalRequestTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_schema_cache()

    def test_dense_strategy_produces_dense_request(self) -> None:
        engine = FakeEngine(CollectionSchema(dense_vector="dense", has_sparse=True))
        request, strategy_used = build_retrieval_request(
            engine=engine,
            collection_name="coll_dense",
            query="pacs payment",
            query_vector=list(QUERY_VECTOR),
            top_k=10,
            strategy="dense",
        )
        self.assertEqual(strategy_used, "dense")
        self.assertFalse(request.hybrid)
        self.assertEqual(request.using_dense_vector, "dense")
        self.assertEqual(request.limit, 10)
        self.assertEqual(request.sparse_indices, ())

    def test_hybrid_without_sparse_vector_falls_back_to_dense(self) -> None:
        engine = FakeEngine(CollectionSchema(dense_vector=None, has_sparse=False))
        request, strategy_used = build_retrieval_request(
            engine=engine,
            collection_name="coll_no_sparse",
            query="pacs payment",
            query_vector=list(QUERY_VECTOR),
            top_k=5,
            strategy="hybrid",
        )
        self.assertEqual(strategy_used, "dense")
        self.assertFalse(request.hybrid)
        self.assertIsNone(request.using_dense_vector)

    def test_hybrid_without_bm25_index_falls_back_to_dense(self) -> None:
        # Collection has a sparse vector but no persisted BM25 index on disk
        # for this (non-existent) collection name -> dense fallback.
        engine = FakeEngine(CollectionSchema(dense_vector="dense", has_sparse=True))
        request, strategy_used = build_retrieval_request(
            engine=engine,
            collection_name="unit_test_no_index_present",
            query="pacs payment",
            query_vector=list(QUERY_VECTOR),
            top_k=5,
            strategy="hybrid",
        )
        self.assertEqual(strategy_used, "dense")
        self.assertFalse(request.hybrid)

    def test_hybrid_with_index_produces_hybrid_request(self) -> None:
        index = Bm25Index("unit_test_hybrid")
        index.build([("p1", "pacs payment message credit"), ("p2", "credit transfer iso20022")])

        engine = FakeEngine(CollectionSchema(dense_vector="dense", has_sparse=True))
        request, strategy_used = build_retrieval_request(
            engine=engine,
            collection_name="unit_test_hybrid_present",
            query="pacs payment",
            query_vector=list(QUERY_VECTOR),
            top_k=7,
            strategy="hybrid",
            bm25_loader=lambda _name: index,
        )

        self.assertEqual(strategy_used, "hybrid")
        self.assertTrue(request.hybrid)
        self.assertEqual(request.using_dense_vector, "dense")
        self.assertGreater(len(request.sparse_indices), 0)
        self.assertEqual(len(request.sparse_indices), len(request.sparse_values))
        self.assertEqual(request.limit, 7)

    def test_schema_probe_failure_is_not_cached(self) -> None:
        # Regression: a failed schema probe (e.g. Qdrant briefly down) must not
        # be cached as "no sparse" -- the next query re-probes and recovers hybrid.
        index = Bm25Index("unit_test_probe_retry")
        index.build([("p1", "pacs payment message credit")])

        engine = FakeEngine(
            schema=CollectionSchema(dense_vector="dense", has_sparse=True),
            schema_error=RuntimeError("Qdrant unavailable"),
        )
        _request, strategy_used = build_retrieval_request(
            engine=engine,
            collection_name="coll_probe_retry",
            query="pacs payment",
            query_vector=list(QUERY_VECTOR),
            top_k=5,
            strategy="hybrid",
            bm25_loader=lambda _name: index,
        )
        self.assertEqual(strategy_used, "dense")  # degraded while the probe fails

        engine.schema_error = None  # store back up
        _request, strategy_used = build_retrieval_request(
            engine=engine,
            collection_name="coll_probe_retry",
            query="pacs payment",
            query_vector=list(QUERY_VECTOR),
            top_k=5,
            strategy="hybrid",
            bm25_loader=lambda _name: index,
        )
        self.assertEqual(strategy_used, "hybrid")  # probe retried -- failure was not cached

    def test_hybrid_query_without_index_tokens_falls_back_to_dense(self) -> None:
        # Index exists but the query contains no token from its vocabulary.
        index = Bm25Index("unit_test_hybrid_empty")
        index.build([("p1", "pacs payment message")])

        engine = FakeEngine(CollectionSchema(dense_vector="dense", has_sparse=True))
        request, strategy_used = build_retrieval_request(
            engine=engine,
            collection_name="unit_test_hybrid_empty_present",
            query="zzzqqq unknown token",
            query_vector=list(QUERY_VECTOR),
            top_k=3,
            strategy="hybrid",
            bm25_loader=lambda _name: index,
        )

        self.assertEqual(strategy_used, "dense")
        self.assertFalse(request.hybrid)


if __name__ == "__main__":
    unittest.main()
