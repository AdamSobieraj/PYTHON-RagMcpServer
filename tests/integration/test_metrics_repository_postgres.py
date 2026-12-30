"""Docker tier (Testcontainers): the IMetricsRepository contract over real Postgres.

CLAUDE.md: one suite run against the fake, the file store AND the real
PostgreSQL container (a fake cannot faithfully reproduce real FK constraints
and SQL filtering). Skipped when Docker is unavailable — the quality gate
stays green on hosts without a daemon.
"""

from __future__ import annotations

import os
import unittest

import psycopg2
import pytest

from rag_mcp_server.adapters.db.metrics_postgres import PostgresMetricsRepository
from rag_mcp_server.config import get_settings
from rag_mcp_server.ports.metrics import IMetricsRepository
from tests.containers import POSTGRES_IMAGE, docker_available
from tests.contracts.test_metrics_repository_contract import _MetricsRepositoryContract

pytestmark = pytest.mark.docker

DB_USER = "rag_metrics"
DB_PASSWORD = "rag_metrics_password"
DB_NAME = "rag_metrics"

# Tables the shared contract suite writes to (clean state per test).
TABLES = ("rag_retrieval_metrics", "rag_generation_metrics", "rag_full_metrics")


def _connect() -> psycopg2.extensions.connection:
    settings = get_settings()
    return psycopg2.connect(
        host=settings.metrics_db_host,
        port=settings.metrics_db_port,
        dbname=settings.metrics_db_name,
        user=settings.metrics_db_user,
        password=settings.metrics_db_password,
    )


def _restore_env(saved: dict[str, str | None]) -> None:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@unittest.skipUnless(docker_available(), "Docker unavailable (Testcontainers tier)")
class PostgresMetricsRepositoryContractTests(unittest.TestCase, _MetricsRepositoryContract):
    """The shared IMetricsRepository contract against a real PostgreSQL container."""

    @classmethod
    def setUpClass(cls) -> None:
        from testcontainers.community.postgres import PostgresContainer

        container = PostgresContainer(POSTGRES_IMAGE, username=DB_USER, password=DB_PASSWORD, dbname=DB_NAME)
        container.start()
        cls.addClassCleanup(container.stop)

        # Point the env layer (config.Settings) at the container before any
        # repository is constructed; the lru_cache on get_settings() is cleared.
        env = {
            "METRICS_DB_HOST": "localhost",
            "METRICS_DB_PORT": str(container.get_exposed_port(5432)),
            "METRICS_DB_NAME": DB_NAME,
            "METRICS_DB_USER": DB_USER,
            "METRICS_DB_PASSWORD": DB_PASSWORD,
        }
        saved = {key: os.environ.get(key) for key in env}
        os.environ.update(env)
        get_settings.cache_clear()
        cls.addClassCleanup(get_settings.cache_clear)
        cls.addClassCleanup(_restore_env, saved)

    def setUp(self) -> None:
        # Clean state per test (CLAUDE.md: no state leaks between tests):
        # schema first, then truncate the tables this suite writes to.
        self.create_repository().initialize_schema()
        connection = _connect()
        try:
            with connection.cursor() as cursor:
                # Single statement + CASCADE: the schema has FKs (generation/full →
                # retrieval), so per-table TRUNCATE fails with FeatureNotSupported.
                cursor.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
            connection.commit()
        finally:
            connection.close()

    def create_repository(self) -> IMetricsRepository:
        return PostgresMetricsRepository()


if __name__ == "__main__":
    unittest.main()
