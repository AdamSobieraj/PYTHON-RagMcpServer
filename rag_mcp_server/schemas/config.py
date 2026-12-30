"""Pydantic schema for the profiled application configuration (config/*.json).

The merged profile config (default.json + <profile>.json + overrides) is
validated against this schema at startup (fail fast on misconfiguration).
Non-secret, per-environment values only -- secrets live in the env layer
(see config.Settings).
"""

from pydantic import BaseModel, ConfigDict, Field


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppConfig(_StrictModel):
    name: str = "RAG MCP Server"
    env: str = "default"


class VectorDbConfig(_StrictModel):
    collection_name: str = "iso20022_remote_70b"
    dimension: int = Field(default=768, gt=0)


class RetrievalConfig(_StrictModel):
    strategy: str = Field(default="dense", pattern="^(dense|hybrid)$")
    default_top_k: int = Field(default=10, gt=0)
    hybrid_prefetch_limit: int = Field(default=50, gt=0)


class MetricsConfig(_StrictModel):
    storage: str = Field(default="file", pattern="^(file|postgres)$")
    file_path: str = "rag_metrics.jsonl"


class S3Config(_StrictModel):
    bucket: str | None = None
    region: str = "eu-north-1"
    input_path: str = "business"


class LoggingConfig(_StrictModel):
    level: str = Field(default="info", pattern="^(debug|info|warning|error)$")
    # "json_output", not "json": the latter collides with BaseModel.json().
    json_output: bool = False


class ProfiledConfigSchema(_StrictModel):
    app: AppConfig = AppConfig()
    vector_db: VectorDbConfig = VectorDbConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    metrics: MetricsConfig = MetricsConfig()
    s3: S3Config = S3Config()
    logging: LoggingConfig = LoggingConfig()
