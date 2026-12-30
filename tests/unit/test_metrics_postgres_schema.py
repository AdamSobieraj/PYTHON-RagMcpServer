"""Unit tests: Postgres metrics schema completeness.

The adapter's INSERT/SELECT statements reference tables and columns that
must exist in POSTGRES_SCHEMA; this guards against a forgotten
CREATE TABLE (the adapter writes and reads rag_chunking_metrics_manual,
which the schema must create).
"""

import re
import unittest

from rag_mcp_server.adapters.db.metrics_postgres import POSTGRES_SCHEMA

# Columns of the rag_chunking_metrics_manual INSERT
# (adapters/db/metrics_postgres.py: insert_chunking_metrics_manual).
MANUAL_CHUNKING_COLUMNS = (
    "id",
    "experiment_id",
    "strategy",
    "source",
    "category",
    "chunk_size",
    "chunk_overlap",
    "batch_size",
    "force_refresh",
    "embedding_model",
    "llm_model",
    "python_version",
    "num_chunks",
    "avg_chunk_len",
    "max_chunk_len",
    "std_chunk_len",
    "empty_chunks",
    "too_short_chunks",
    "over_limit_chunks",
    "over_limit_ratio",
    "coverage",
    "coherence",
    "embedding_http_requests",
    "texts_embedded",
    "llm_calls",
    "fallbacks",
    "chunking_ms",
    "embedding_ms",
    "storage_ms",
    "total_ms",
    "timestamp",
    "created_at",
)


def _table_ddl(table: str) -> str:
    # NOTE: the DDL source uses `\` line continuations, so in the runtime
    # string whitespace between tokens is collapsed -- match it flexibly.
    match = re.search(rf"CREATE TABLE IF NOT EXISTS {table}\s+\(.*?\);", POSTGRES_SCHEMA, flags=re.S)
    assert match is not None, f"{table} is missing from POSTGRES_SCHEMA"
    return match.group(0)


class PostgresSchemaCompletenessTests(unittest.TestCase):
    def test_all_expected_tables_are_declared(self) -> None:
        for table in (
            "rag_retrieval_metrics",
            "rag_generation_metrics",
            "rag_full_metrics",
            "rag_chunking_metrics",
            "rag_chunking_metrics_manual",
            "rag_cost_metrics",
        ):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table}", POSTGRES_SCHEMA)

    def test_manual_chunking_table_is_serial_id(self) -> None:
        ddl = _table_ddl("rag_chunking_metrics_manual")
        self.assertIn("id SERIAL PRIMARY KEY", ddl)

    def test_manual_chunking_table_covers_insert_columns(self) -> None:
        ddl = _table_ddl("rag_chunking_metrics_manual")
        for column in MANUAL_CHUNKING_COLUMNS:
            self.assertIn(column, ddl, f"column {column!r} is missing from the DDL")


if __name__ == "__main__":
    unittest.main()
