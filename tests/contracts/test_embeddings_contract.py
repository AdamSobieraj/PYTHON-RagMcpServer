"""Embeddings port contract: every implementation (fake + real client) satisfies these.

The real client (``LocalEmbeddingClient``) runs against ``httpx.MockTransport`` --
the network is mocked at the boundary, no real HTTP leaves the process.
"""

import json
import unittest

import httpx

from rag_mcp_server.adapters.http.embeddings import LocalEmbeddingClient
from rag_mcp_server.ports.embeddings import Embeddings
from tests.contracts.base import _Asserts
from tests.fakes import FakeEmbedder

DIMENSIONS = 4
TEXTS = ["płatność SEPA", "message MT103", "credit transfer pacs"]


def _deterministic_handler(request: httpx.Request) -> httpx.Response:
    """A spec-compliant embeddings server: one vector per input text, input order."""
    payload = json.loads(request.content.decode("utf-8"))
    raw_input = payload.get("input", "")
    texts = raw_input if isinstance(raw_input, list) else [raw_input]
    data = [
        {
            "object": "embedding",
            "index": i,
            "embedding": [round((i + 1) / 10.0 + j / 100.0, 6) for j in range(DIMENSIONS)],
        }
        for i in range(len(texts))
    ]
    return httpx.Response(
        status_code=200,
        json={"object": "list", "data": data, "model": "contract-model", "usage": {"prompt_tokens": 1}},
    )


class _EmbeddingsContract(_Asserts):
    def create_embedder(self) -> Embeddings:
        raise NotImplementedError

    def test_empty_batch_returns_no_vectors(self) -> None:
        self.assertEqual(self.create_embedder().embed_documents([]), [])

    def test_batch_returns_one_vector_per_text(self) -> None:
        vectors = self.create_embedder().embed_documents(TEXTS)
        self.assertEqual(len(vectors), len(TEXTS))
        self.assertTrue(all(isinstance(v, list) and v for v in vectors))

    def test_vectors_have_consistent_dimensionality(self) -> None:
        vectors = self.create_embedder().embed_documents(TEXTS)
        self.assertEqual(len({len(v) for v in vectors}), 1)

    def test_same_text_gives_the_same_vector(self) -> None:
        embedder = self.create_embedder()
        self.assertEqual(embedder.embed_query("ISO 20022"), embedder.embed_query("ISO 20022"))

    def test_single_document_matches_the_query_vector(self) -> None:
        embedder = self.create_embedder()
        self.assertEqual(embedder.embed_documents(["płatność SEPA"])[0], embedder.embed_query("płatność SEPA"))


class FakeEmbedderContractTests(unittest.TestCase, _EmbeddingsContract):
    def create_embedder(self) -> Embeddings:
        return FakeEmbedder(dimensions=DIMENSIONS)


class LocalEmbeddingClientContractTests(unittest.TestCase, _EmbeddingsContract):
    def create_embedder(self) -> Embeddings:
        return LocalEmbeddingClient(
            base_url="http://127.0.0.1:11434/v1/embeddings",
            dimensions=DIMENSIONS,
            batch_size=2,  # forces the multi-batch path on 3 texts
            max_retries=1,
            timeout=5.0,
            ssl_verify=False,
            transport=httpx.MockTransport(_deterministic_handler),
            sleep=lambda _delay: None,
        )


if __name__ == "__main__":
    unittest.main()
