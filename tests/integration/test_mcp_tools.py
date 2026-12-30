"""Integration tier (mocked-only): MCP server tools through the real factory.

``create_mcp_server()`` builds the delivery layer (FastMCP) with the real tool
registrations. External boundaries (retrieval engine, embedder, clock, S3) are
overridden at the composition root via ``bootstrap.set_*``. Tools are invoked
through the FastMCP API (``call_tool``), so the assertions match the string
contract an MCP client actually sees — including user-facing error messages
instead of raised exceptions.
"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.tools.base import ToolResult
from mcp.types import TextContent

from rag_mcp_server import bootstrap
from rag_mcp_server.adapters.file.metrics_jsonl import FileMetricsRepository
from rag_mcp_server.app.server import create_mcp_server
from rag_mcp_server.domain.errors import NotFoundError
from rag_mcp_server.domain.retrieval import ScoredChunk
from rag_mcp_server.domain.s3 import S3TextObject
from rag_mcp_server.features.metrics.service import metrics_collector
from rag_mcp_server.features.rag.service import reset_schema_cache
from tests.fakes import FakeClock, FakeEmbedder, FakeEngine, FakeS3Service

QUERY = "Jak przebiega proces autoryzacji transakcji SEPA?"
COLLECTION = "iso20022_chunks"
S3_URI = "s3://docs-bucket/iso20022/sepa-credit-transfer.md"

CHUNKS = [
    ScoredChunk(
        id="point-1",
        score=0.91,
        payload={
            "phrase": "The SEPA Credit Transfer authorization flow verifies the mandate before settlement.",
            "title": "SEPA Credit Transfer — Authorization",
        },
    ),
]


def _tool_text(result: ToolResult) -> str:
    """Join the tool result's text content (the string contract for MCP clients)."""
    return "\n".join(item.text for item in result.content if isinstance(item, TextContent))


class McpToolsIntegrationTests(unittest.TestCase):
    """End-to-end tool calls: real factory + composition-root fakes."""

    def setUp(self) -> None:
        original_repository = metrics_collector.repository
        tempdir = tempfile.TemporaryDirectory(prefix="mcp_tools_metrics_")
        self.addCleanup(tempdir.cleanup)
        metrics_collector.attach(FileMetricsRepository(str(Path(tempdir.name) / "rag_metrics.jsonl")))

        bootstrap.set_query_engine(FakeEngine(chunks=CHUNKS))
        bootstrap.set_embedder(FakeEmbedder())
        bootstrap.set_clock(FakeClock())

        self.s3_service = FakeS3Service()
        self.s3_service.text_object = S3TextObject(
            text="# SEPA Credit Transfer\n\nFull document body.", content_length=48
        )
        self.s3_service.range_text_object = S3TextObject(
            text="Full document body.",
            content_length=19,
            content_range="bytes 10-28/48",
        )
        bootstrap.set_s3_document_service(self.s3_service)

        self.addCleanup(bootstrap.reset_rag_resources)
        self.addCleanup(bootstrap.reset_clock)
        self.addCleanup(metrics_collector.attach, original_repository)
        reset_schema_cache()
        self.addCleanup(reset_schema_cache)

        self.server: FastMCP = create_mcp_server()

    def _call(self, name: str, arguments: dict[str, str | int | None]) -> tuple[bool, str]:
        result = asyncio.run(self.server.call_tool(name, arguments, run_middleware=False))
        return bool(result.is_error), _tool_text(result)

    def test_list_tools_exposes_all_three_tools(self) -> None:
        tools = asyncio.run(self.server.list_tools(run_middleware=False))
        self.assertEqual(
            {tool.name for tool in tools},
            {"query_knowledge_base", "get_s3_markdown_document", "get_s3_markdown_document_range"},
        )

    def test_query_knowledge_base_returns_formatted_chunks(self) -> None:
        is_error, text = self._call(
            "query_knowledge_base",
            {"query": QUERY, "collection_name": f"  {COLLECTION}  ", "top_k": 3},
        )

        self.assertFalse(is_error)
        self.assertIn("--- DOKUMENT 1 (Relewancja: 0.9100) ---", text)
        self.assertIn("SEPA Credit Transfer — Authorization", text)

    def test_query_knowledge_base_blank_collection_returns_validation_message(self) -> None:
        is_error, text = self._call("query_knowledge_base", {"query": QUERY, "collection_name": "   "})

        # The tool never raises: the DomainError is translated to a user message.
        self.assertFalse(is_error)
        self.assertIn("Nieprawidłowe parametry", text)

    def test_query_knowledge_base_not_found_returns_user_facing_message(self) -> None:
        bootstrap.set_query_engine(FakeEngine(error=NotFoundError("collection 'iso20022_chunks' not found")))

        is_error, text = self._call("query_knowledge_base", {"query": QUERY, "collection_name": COLLECTION})

        self.assertFalse(is_error)
        self.assertIn("Nie znaleziono zasobu", text)
        self.assertIn("not found", text)

    def test_query_knowledge_base_unexpected_error_is_wrapped_and_formatted(self) -> None:
        bootstrap.set_query_engine(FakeEngine(error=ValueError("boom")))

        is_error, text = self._call("query_knowledge_base", {"query": QUERY, "collection_name": COLLECTION})

        self.assertFalse(is_error)
        self.assertIn("Błąd podczas przeszukiwania bazy wiedzy: boom", text)

    def test_get_s3_markdown_document_returns_full_document(self) -> None:
        is_error, text = self._call("get_s3_markdown_document", {"s3_uri": S3_URI})

        self.assertFalse(is_error)
        self.assertIn("Source (file): s3://docs-bucket/iso20022/sepa-credit-transfer.md", text)
        self.assertIn("Full document body.", text)
        # The composition-root service was used with the parsed URI parts.
        self.assertEqual(self.s3_service.bucket_name, "docs-bucket")
        self.assertEqual(self.s3_service.object_key, "iso20022/sepa-credit-transfer.md")

    def test_get_s3_markdown_document_range_returns_requested_range(self) -> None:
        is_error, text = self._call("get_s3_markdown_document_range", {"s3_uri": S3_URI, "start_byte": 10})

        self.assertFalse(is_error)
        self.assertIn("Requested range: bytes=10-", text)
        self.assertIn("S3 content range: bytes 10-28/48", text)
        self.assertIn("Full document body.", text)
        self.assertEqual(self.s3_service.start_byte, 10)
        self.assertIsNone(self.s3_service.end_byte)

    def test_get_s3_markdown_document_range_invalid_range_returns_validation_message(self) -> None:
        is_error, text = self._call(
            "get_s3_markdown_document_range",
            {"s3_uri": S3_URI, "start_byte": 20, "end_byte": 5},
        )

        self.assertFalse(is_error)
        self.assertIn("Nieprawidłowe parametry", text)
