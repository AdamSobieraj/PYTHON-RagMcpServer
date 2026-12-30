"""Unit tests of the MCP server surface: tool wrappers, descriptions, top_k, S3 helpers."""

import unittest

from rag_mcp_server.app.server import (
    DEFAULT_GENERIC_RAG_TOOL_DESCRIPTION,
    DEFAULT_S3_DOCUMENT_RANGE_TOOL_DESCRIPTION,
    DEFAULT_S3_DOCUMENT_TOOL_DESCRIPTION,
    resolve_generic_rag_tool_description,
    resolve_s3_document_range_tool_description,
    resolve_s3_document_tool_description,
    run_generic_collection_rag,
)
from rag_mcp_server.config import Settings
from rag_mcp_server.config_loader import ProfiledConfig
from rag_mcp_server.domain.errors import ValidationError
from rag_mcp_server.domain.s3 import (
    ResolvedS3Object,
    S3TextObject,
    parse_s3_uri,
)
from rag_mcp_server.features.documents.service import (
    fetch_markdown_document,
    fetch_markdown_document_range,
)
from rag_mcp_server.features.rag.service import (
    DEFAULT_VECTOR_AMOUNT_RAG,
    resolve_top_k,
)
from tests.fakes import FakeS3Service


def _profiled_config(retrieval: dict[str, object]) -> ProfiledConfig:
    return ProfiledConfig(data={"retrieval": dict(retrieval)}, profile="test", source_paths=[])


class KnowledgeBaseMcpServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_generic_collection_rag_passes_trimmed_collection_name(self) -> None:
        captured: dict[str, object] = {}

        def fake_run_rag(
            query: str,
            collection_name: str,
            top_k: int | None = None,
        ) -> str:
            captured["query"] = query
            captured["collection_name"] = collection_name
            captured["top_k"] = top_k
            return "ok"

        result = await run_generic_collection_rag(
            "Explain pacs.008",
            "  iso20022_business  ",
            7,
            run_rag=fake_run_rag,
        )

        self.assertEqual(result, "ok")
        self.assertEqual(captured["query"], "Explain pacs.008")
        self.assertEqual(captured["collection_name"], "iso20022_business")
        self.assertEqual(captured["top_k"], 7)

    async def test_run_generic_collection_rag_requires_collection_name(self) -> None:
        def fake_run_rag(query: str, collection_name: str, top_k: int | None = None) -> str:
            return "unused"

        with self.assertRaisesRegex(ValidationError, "collection_name"):
            await run_generic_collection_rag(
                "Explain pacs.008",
                "   ",
                run_rag=fake_run_rag,
            )


class KnowledgeBaseMcpServerConfigTests(unittest.TestCase):
    def test_resolve_generic_rag_tool_description_uses_settings_override(self) -> None:
        settings = Settings(knowledge_base_rag_tool_description="Custom MCP tool description.")
        self.assertEqual(
            resolve_generic_rag_tool_description(settings=settings),
            "Custom MCP tool description.",
        )

    def test_resolve_generic_rag_tool_description_falls_back_for_blank_value(self) -> None:
        settings = Settings(knowledge_base_rag_tool_description="   ")
        self.assertEqual(
            resolve_generic_rag_tool_description(settings=settings),
            DEFAULT_GENERIC_RAG_TOOL_DESCRIPTION,
        )

    def test_resolve_s3_document_tool_description_uses_settings_override(self) -> None:
        settings = Settings(s3_document_tool_description="Custom S3 document tool.")
        self.assertEqual(
            resolve_s3_document_tool_description(settings=settings),
            "Custom S3 document tool.",
        )

    def test_resolve_s3_document_tool_description_falls_back_for_blank_value(self) -> None:
        settings = Settings(s3_document_tool_description="   ")
        self.assertEqual(
            resolve_s3_document_tool_description(settings=settings),
            DEFAULT_S3_DOCUMENT_TOOL_DESCRIPTION,
        )

    def test_resolve_s3_document_range_tool_description_uses_settings_override(self) -> None:
        settings = Settings(s3_document_range_tool_description="Custom S3 range tool.")
        self.assertEqual(
            resolve_s3_document_range_tool_description(settings=settings),
            "Custom S3 range tool.",
        )

    def test_resolve_s3_document_range_tool_description_falls_back_for_blank_value(self) -> None:
        settings = Settings(s3_document_range_tool_description="   ")
        self.assertEqual(
            resolve_s3_document_range_tool_description(settings=settings),
            DEFAULT_S3_DOCUMENT_RANGE_TOOL_DESCRIPTION,
        )


class GenericRagTopKTests(unittest.TestCase):
    def test_resolve_top_k_prefers_explicit_value(self) -> None:
        config = _profiled_config({"default_top_k": 25})
        self.assertEqual(resolve_top_k(3, config=config), 3)

    def test_resolve_top_k_reads_config_when_value_not_provided(self) -> None:
        config = _profiled_config({"default_top_k": 12})
        self.assertEqual(resolve_top_k(config=config), 12)

    def test_resolve_top_k_falls_back_to_code_default_for_missing_key(self) -> None:
        config = _profiled_config({})
        self.assertEqual(resolve_top_k(config=config), DEFAULT_VECTOR_AMOUNT_RAG)

    def test_resolve_top_k_rejects_non_positive_explicit_value(self) -> None:
        with self.assertRaisesRegex(ValidationError, "top_k"):
            resolve_top_k(0)


class S3DocumentHelperTests(unittest.TestCase):
    def test_parse_s3_uri_extracts_bucket_and_key(self) -> None:
        self.assertEqual(
            parse_s3_uri("s3://agent-documents/business/General/file.md"),
            ResolvedS3Object(
                bucket_name="agent-documents",
                object_key="business/General/file.md",
            ),
        )

    def test_parse_s3_uri_rejects_blank_value(self) -> None:
        with self.assertRaisesRegex(ValidationError, "s3_uri"):
            parse_s3_uri("   ")

    def test_parse_s3_uri_rejects_non_s3_scheme(self) -> None:
        with self.assertRaisesRegex(ValidationError, "s3://"):
            parse_s3_uri("https://bucket.example.com/key.md")

    def test_parse_s3_uri_rejects_missing_bucket(self) -> None:
        with self.assertRaisesRegex(ValidationError, "bucket"):
            parse_s3_uri("s3://")

    def test_parse_s3_uri_rejects_missing_key(self) -> None:
        with self.assertRaisesRegex(ValidationError, "object key"):
            parse_s3_uri("s3://agent-documents")

    def test_fetch_markdown_document_formats_response(self) -> None:
        fake_service = FakeS3Service()
        fake_service.text_object = S3TextObject(
            text="# Header\n\nFull markdown body.\n",
            content_length=29,
            etag="etag-123",
        )

        result = fetch_markdown_document(
            s3_uri="s3://agent-documents/business/General/file.md",
            s3_service=fake_service,
        )

        self.assertEqual(fake_service.bucket_name, "agent-documents")
        self.assertEqual(fake_service.object_key, "business/General/file.md")
        self.assertIn(
            "Source (file): s3://agent-documents/business/General/file.md",
            result,
        )
        self.assertIn("Returned bytes: 29", result)
        self.assertIn("# Header", result)

    def test_fetch_markdown_document_range_uses_requested_range(self) -> None:
        fake_service = FakeS3Service()
        fake_service.range_text_object = S3TextObject(
            text="## Partial\n\nExcerpt",
            content_length=18,
            content_range="bytes 100-140/1024",
            etag="etag-456",
        )

        result = fetch_markdown_document_range(
            s3_uri="s3://agent-documents/business/General/file.md",
            start_byte=100,
            end_byte=140,
            s3_service=fake_service,
        )

        self.assertEqual(fake_service.bucket_name, "agent-documents")
        self.assertEqual(fake_service.object_key, "business/General/file.md")
        self.assertEqual(fake_service.start_byte, 100)
        self.assertEqual(fake_service.end_byte, 140)
        self.assertIn("Requested range: bytes=100-140", result)
        self.assertIn("S3 content range: bytes 100-140/1024", result)
        self.assertIn("## Partial", result)

    def test_fetch_markdown_document_range_rejects_invalid_ranges(self) -> None:
        with self.assertRaisesRegex(ValidationError, "end_byte"):
            fetch_markdown_document_range(
                s3_uri="s3://agent-documents/business/General/file.md",
                start_byte=20,
                end_byte=10,
            )


if __name__ == "__main__":
    unittest.main()
