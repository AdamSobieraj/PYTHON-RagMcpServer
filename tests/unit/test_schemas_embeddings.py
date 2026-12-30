"""Unit tests: schemas.embeddings (pydantic boundary contract)."""

import unittest

from pydantic import ValidationError as PydanticValidationError

from rag_mcp_server.schemas.embeddings import EmbeddingResponse, EmbeddingUsage


class EmbeddingResponseSchemaTests(unittest.TestCase):
    def test_minimal_valid_response(self) -> None:
        body = EmbeddingResponse.model_validate(
            {
                "data": [
                    {"index": 0, "embedding": [0.1, -0.2]},
                    {"index": 1, "embedding": [0.3]},
                ],
            },
        )
        self.assertEqual(len(body.data), 2)
        self.assertEqual(body.data[0].embedding, [0.1, -0.2])
        self.assertIsNone(body.usage)

    def test_vendor_specific_extra_fields_are_ignored(self) -> None:
        body = EmbeddingResponse.model_validate(
            {
                "object": "list",
                "model": "bge-m3",
                "unknown_vendor_field": {"nested": True},
                "data": [{"index": 0, "embedding": [1.0], "vendor_extra": "x"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
            },
        )
        self.assertEqual(body.data[0].embedding, [1.0])
        assert body.usage is not None
        self.assertEqual(body.usage.prompt_tokens, 5)

    def test_missing_data_rejected(self) -> None:
        with self.assertRaises(PydanticValidationError):
            EmbeddingResponse.model_validate({"model": "bge-m3"})

    def test_non_numeric_embedding_rejected(self) -> None:
        with self.assertRaises(PydanticValidationError):
            EmbeddingResponse.model_validate({"data": [{"index": 0, "embedding": ["not", "numbers"]}]})

    def test_usage_is_optional(self) -> None:
        body = EmbeddingResponse.model_validate({"data": [{"embedding": [0.5]}]})
        self.assertIsNone(body.usage)

    def test_usage_fields_accept_int_or_none(self) -> None:
        usage = EmbeddingUsage.model_validate({"prompt_tokens": 3, "completion_tokens": None, "total_tokens": 3})
        self.assertEqual(usage.prompt_tokens, 3)
        self.assertIsNone(usage.completion_tokens)


if __name__ == "__main__":
    unittest.main()
