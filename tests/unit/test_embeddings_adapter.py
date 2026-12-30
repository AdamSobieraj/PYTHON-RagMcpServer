"""Unit tests: adapters.http.embeddings (httpx.MockTransport + fake sleep).

The adapter is exercised at its HTTP boundary only: no network, no real
sleeping (the backoff ``sleep`` is a recorder), no vendor SDK.
"""

import json
import unittest
from collections.abc import Callable
from typing import Any

import httpx

from rag_mcp_server.adapters.http.embeddings import LocalEmbeddingClient
from rag_mcp_server.domain.errors import (
    DomainError,
    TransientError,
    UnauthorizedError,
    ValidationError,
)

Handler = Callable[[httpx.Request], httpx.Response]

BASE_URL = "http://localhost:9999/v1/embeddings"


class _Recorder:
    """Records handler calls, request bodies and fake-sleep delays."""

    def __init__(self, handler: Handler) -> None:
        self._handler = handler
        self.calls = 0
        self.bodies: list[dict[str, Any]] = []
        self.sleeps: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.bodies.append(json.loads(request.content))
        return self._handler(request)

    def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)


def _make_client(recorder: _Recorder, **overrides: Any) -> LocalEmbeddingClient:
    kwargs: dict[str, Any] = {
        "base_url": BASE_URL,
        "dimensions": 8,
        "model": "test-embed",
        "base_delay": 0.0,
        "ssl_verify": True,
        "transport": httpx.MockTransport(recorder),
        "sleep": recorder.sleep,
    }
    kwargs.update(overrides)
    return LocalEmbeddingClient(**kwargs)


class ConstructorValidationTests(unittest.TestCase):
    def test_missing_base_url_raises_domain_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            LocalEmbeddingClient(base_url=None, dimensions=8)

    def test_missing_dimensions_raises_domain_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            LocalEmbeddingClient(base_url=BASE_URL, dimensions=None)

    def test_non_http_scheme_rejected_by_url_guard(self) -> None:
        with self.assertRaises(ValidationError):
            LocalEmbeddingClient(base_url="file:///tmp/embeddings", dimensions=8)


class SuccessPathTests(unittest.TestCase):
    def test_embed_documents_sorts_results_by_index(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [1.0] * 8},
                        {"index": 0, "embedding": [2.0] * 8},
                    ],
                    "usage": {"prompt_tokens": 10, "total_tokens": 10},
                },
            )

        recorder = _Recorder(handler)
        client = _make_client(recorder)
        result = client.embed_documents(["a", "b"])

        self.assertEqual(result, [[2.0] * 8, [1.0] * 8])
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(client.http_requests, 1)
        self.assertEqual(client.texts_embedded, 2)

    def test_embed_documents_empty_input_makes_no_http_call(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(200, json={"data": []}))
        client = _make_client(recorder)
        self.assertEqual(client.embed_documents([]), [])
        self.assertEqual(recorder.calls, 0)

    def test_embed_query_blank_text_returns_zeros_without_http(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(500))
        client = _make_client(recorder)
        self.assertEqual(client.embed_query("   "), [0.0] * 8)
        self.assertEqual(recorder.calls, 0)

    def test_embed_query_sends_single_element_list(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.3] * 8}]}))
        client = _make_client(recorder)
        result = client.embed_query("  iso20022 pacs \n ")

        self.assertEqual(result, [0.3] * 8)
        self.assertEqual(recorder.bodies[0]["input"], ["iso20022 pacs"])
        self.assertEqual(client.texts_embedded, 1)

    def test_embed_documents_splits_into_batches(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            texts = body["input"]
            data = [{"index": i, "embedding": [float(len(texts))] * 8} for i in range(len(texts))]
            return httpx.Response(200, json={"data": data})

        recorder = _Recorder(handler)
        client = _make_client(recorder, batch_size=2)
        result = client.embed_documents(["a", "b", "c"])

        self.assertEqual(len(result), 3)
        self.assertEqual(len(recorder.bodies), 2)
        self.assertEqual(len(recorder.bodies[0]["input"]), 2)
        self.assertEqual(len(recorder.bodies[1]["input"]), 1)
        self.assertEqual(client.texts_embedded, 3)


class ErrorTranslationTests(unittest.TestCase):
    def test_401_maps_to_unauthorized_without_retry(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(401, json={"error": "denied"}))
        client = _make_client(recorder)
        with self.assertRaises(UnauthorizedError):
            client.embed_documents(["a"])
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(recorder.sleeps, [])

    def test_500_then_200_retries_once_and_succeeds(self) -> None:
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(500, json={"error": "boom"})
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5] * 8}]})

        recorder = _Recorder(handler)
        client = _make_client(recorder)
        result = client.embed_documents(["a"])

        self.assertEqual(result, [[0.5] * 8])
        self.assertEqual(recorder.calls, 2)
        self.assertEqual(len(recorder.sleeps), 1)
        self.assertGreaterEqual(recorder.sleeps[0], 0.1)
        self.assertLessEqual(recorder.sleeps[0], 1.5)

    def test_transient_exhaustion_raises_last_transient_error(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(503, json={"error": "busy"}))
        client = _make_client(recorder, max_retries=2)
        with self.assertRaises(TransientError) as ctx:
            client.embed_documents(["a"])
        self.assertEqual(recorder.calls, 2)
        self.assertEqual(len(recorder.sleeps), 1)
        self.assertIsInstance(ctx.exception, DomainError)

    def test_400_on_string_input_is_retried_with_a_list(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if isinstance(body["input"], str):
                return httpx.Response(400, json={"error": "input must be a list"})
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.9] * 8}]})

        recorder = _Recorder(handler)
        client = _make_client(recorder)
        result = client._post_with_retry({"input": "hello", "model": "test-embed"})

        self.assertEqual(result, [[0.9] * 8])
        self.assertEqual(len(recorder.bodies), 2)
        self.assertEqual(recorder.bodies[0]["input"], "hello")
        self.assertEqual(recorder.bodies[1]["input"], ["hello"])

    def test_malformed_200_body_maps_to_validation_error(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(200, json={"unexpected": True}))
        client = _make_client(recorder)
        with self.assertRaises(ValidationError):
            client.embed_documents(["a"])
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(recorder.sleeps, [])

    def test_empty_data_array_maps_to_validation_error(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(200, json={"data": []}))
        client = _make_client(recorder)
        with self.assertRaises(ValidationError):
            client.embed_documents(["a"])
        self.assertEqual(recorder.calls, 1)

    def test_non_json_response_maps_to_validation_error(self) -> None:
        response = httpx.Response(200, content=b"not-json", headers={"Content-Type": "text/plain"})
        recorder = _Recorder(lambda request: response)
        client = _make_client(recorder)
        with self.assertRaises(ValidationError):
            client.embed_documents(["a"])

    def test_transport_failure_maps_to_transient_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        recorder = _Recorder(handler)
        client = _make_client(recorder, max_retries=1)
        with self.assertRaises(TransientError) as ctx:
            client.embed_documents(["a"])
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(recorder.sleeps, [])
        self.assertIsNotNone(ctx.exception.__cause__)


class ResponseValidationTests(unittest.TestCase):
    def test_embed_query_rejects_wrong_dimension_vector(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 4}]}))
        client = _make_client(recorder)
        with self.assertRaises(ValidationError):
            client.embed_query("pacs")
        self.assertEqual(recorder.calls, 1)

    def test_embed_documents_rejects_missing_vectors(self) -> None:
        recorder = _Recorder(lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * 8}]}))
        client = _make_client(recorder)
        with self.assertRaises(ValidationError):
            client.embed_documents(["a", "b"])
        self.assertEqual(recorder.calls, 1)


if __name__ == "__main__":
    unittest.main()
