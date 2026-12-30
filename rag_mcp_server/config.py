"""Environment layer -- the ONLY module in the project that reads os.environ.

Two configuration layers (CLAUDE.md "Configuration"):

1. **Environment** (this file) -- DSNs, credentials, backend selection,
   cost parameters. Validated at startup by a pydantic ``BaseSettings``
   class; ``.env`` is loaded here (and nowhere else). Secrets live in the
   deploy secret store / ``.env`` and are read from the environment at
   runtime -- never in the repo, never in the profiled JSON config.
2. **Profiled app config** (``config_loader.py`` + ``config/*.json``) --
   non-secret, per-environment values (strategy, limits, collection name,
   paths), validated by ``schemas.config.ProfiledConfigSchema``.

This module is the single environment boundary: it reads the process
environment for ``APP_PROFILE``, ``APP__*`` overrides and ``APP_CONFIG_PATH``
and injects them into the pure loader. Nothing outside this module may call
``os.environ`` / ``os.getenv``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_mcp_server.config_loader import ProfiledConfig, load_config

ENV_PROFILE_VAR = "APP_PROFILE"
ENV_RUNTIME_CONFIG_VAR = "APP_CONFIG_PATH"
ENV_OVERRIDE_PREFIX = "APP__"


class Settings(BaseSettings):
    """Validated environment settings (secrets, endpoints, connection params)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- Vector store (Qdrant) ---
    qdrant_url: str = Field(
        default="http://127.0.0.1:6333", validation_alias=AliasChoices("qdrant_url", "QDRANT_API", "QDRANT_URL")
    )
    qdrant_api_key: str | None = Field(default=None, validation_alias=AliasChoices("qdrant_api_key", "QDRANT_API_KEY"))

    # --- Embeddings service ---
    embedding_base_url: str | None = Field(
        default=None, validation_alias=AliasChoices("embedding_base_url", "EMBEDDING_BASE_URL")
    )
    embedding_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("embedding_api_key", "EMBEDDING_API_KEY")
    )
    embedding_model: str = Field(default="bge-m3", validation_alias=AliasChoices("embedding_model", "EMBEDDING_MODEL"))
    embedding_dim: int | None = Field(default=None, validation_alias=AliasChoices("embedding_dim", "EMBEDDING_DIM"))
    embedding_max_retries: int = Field(
        default=3, ge=0, validation_alias=AliasChoices("embedding_max_retries", "EMBEDDING_MAX_RETRIES")
    )
    embedding_delay: float = Field(
        default=1.0, ge=0.0, validation_alias=AliasChoices("embedding_delay", "EMBEDDING_DELAY")
    )
    embedding_timeout: float = Field(
        default=600.0, gt=0.0, validation_alias=AliasChoices("embedding_timeout", "EMBEDDING_TIMEOUT")
    )
    embedding_batch_size: int = Field(
        default=16, ge=1, validation_alias=AliasChoices("embedding_batch_size", "EMBEDDING_BATCH_SIZE")
    )
    embedding_append_eos: bool = Field(
        default=False, validation_alias=AliasChoices("embedding_append_eos", "EMBEDDING_APPEND_EOS")
    )
    embedding_eos_token: str = Field(
        default="", validation_alias=AliasChoices("embedding_eos_token", "EMBEDDING_EOS_TOKEN")
    )

    # --- S3-compatible object storage ---
    s3_akid: str | None = Field(default=None, validation_alias=AliasChoices("s3_akid", "S3_AKID"))
    s3_sk: str | None = Field(default=None, validation_alias=AliasChoices("s3_sk", "S3_SK"))
    s3_region: str = Field(default="eu-north-1", validation_alias=AliasChoices("s3_region", "S3_REGION", "AWS_REGION"))
    s3_endpoint: str | None = Field(default=None, validation_alias=AliasChoices("s3_endpoint", "S3_ENDPOINT"))
    s3_ssl_verify: bool | None = Field(
        default=None, validation_alias=AliasChoices("s3_ssl_verify", "S3_SSL_VERIFY", "AWS_SSL_VERIFY")
    )
    s3_ca_bundle: str | None = Field(
        default=None, validation_alias=AliasChoices("s3_ca_bundle", "S3_CA_BUNDLE", "AWS_CA_BUNDLE")
    )
    s3_bucket: str | None = Field(default=None, validation_alias=AliasChoices("s3_bucket", "S3_BUCKET"))

    # --- Metrics database (Postgres backend) ---
    metrics_db_host: str = Field(
        default="localhost", validation_alias=AliasChoices("metrics_db_host", "METRICS_DB_HOST")
    )
    metrics_db_port: int = Field(
        default=5432, ge=1, le=65535, validation_alias=AliasChoices("metrics_db_port", "METRICS_DB_PORT")
    )
    metrics_db_name: str = Field(
        default="rag_metrics", validation_alias=AliasChoices("metrics_db_name", "METRICS_DB_NAME")
    )
    metrics_db_user: str = Field(
        default="postgres", validation_alias=AliasChoices("metrics_db_user", "METRICS_DB_USER")
    )
    metrics_db_password: str = Field(
        default="", validation_alias=AliasChoices("metrics_db_password", "METRICS_DB_PASSWORD")
    )
    metrics_db_pool_min: int = Field(
        default=1, ge=0, validation_alias=AliasChoices("metrics_db_pool_min", "METRICS_DB_POOL_MIN")
    )
    metrics_db_pool_max: int = Field(
        default=10, ge=1, validation_alias=AliasChoices("metrics_db_pool_max", "METRICS_DB_POOL_MAX")
    )

    # --- Cost tracking (USD per 1M tokens) ---
    cost_input_per_mtoken: float = Field(
        default=0.0, ge=0.0, validation_alias=AliasChoices("cost_input_per_mtoken", "COST_INPUT_PER_MTOKEN")
    )
    cost_output_per_mtoken: float = Field(
        default=0.0, ge=0.0, validation_alias=AliasChoices("cost_output_per_mtoken", "COST_OUTPUT_PER_MTOKEN")
    )

    # --- MCP tool descriptions (operator overrides) ---
    knowledge_base_rag_tool_description: str | None = Field(
        default=None,
        validation_alias=AliasChoices("knowledge_base_rag_tool_description", "KNOWLEDGE_BASE_RAG_TOOL_DESCRIPTION"),
    )
    s3_document_tool_description: str | None = Field(
        default=None, validation_alias=AliasChoices("s3_document_tool_description", "S3_DOCUMENT_TOOL_DESCRIPTION")
    )
    s3_document_range_tool_description: str | None = Field(
        default=None,
        validation_alias=AliasChoices("s3_document_range_tool_description", "S3_DOCUMENT_RANGE_TOOL_DESCRIPTION"),
    )

    # --- Outbound HTTP behaviour ---
    ssl_verify: bool = Field(default=False, validation_alias=AliasChoices("ssl_verify", "SSL_VERIFY"))
    trust_env_false: bool = Field(default=False, validation_alias=AliasChoices("trust_env_false", "TRUST_ENV_FALSE"))
    trust_env_true: bool = Field(default=False, validation_alias=AliasChoices("trust_env_true", "TRUST_ENV_TRUE"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings instance (validated env layer)."""
    return Settings()


def config_dir() -> Path:
    """Project ``config/`` directory (sibling of the package)."""
    return Path(__file__).resolve().parent.parent / "config"


@lru_cache(maxsize=1)
def get_profiled_config() -> ProfiledConfig:
    """Return the process-wide profiled configuration.

    Reads the profile name, ``APP__*`` override variables and the mounted
    runtime config location from the process environment (this module is the
    only environment reader) and hands them to the pure loader.
    """
    env_overrides = {name: value for name, value in os.environ.items() if name.startswith(ENV_OVERRIDE_PREFIX)}
    runtime_config_path = os.environ.get(ENV_RUNTIME_CONFIG_VAR)
    return load_config(
        config_dir(),
        env_profile=os.environ.get(ENV_PROFILE_VAR),
        env_overrides=env_overrides,
        runtime_config_path=runtime_config_path,
    )
