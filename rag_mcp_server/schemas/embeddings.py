"""Boundary contract: OpenAI-compatible embeddings API response.

The response is a payload from outside the process; per CLAUDE.md it is
validated at the boundary before any service code sees it. Vendor-specific
extra fields (``object``, ``model`` per item, ...) are ignored -- shape and
types are enforced.
"""

from pydantic import BaseModel, ConfigDict


class _VendorModel(BaseModel):
    # External API data: be lenient about unknown fields, strict about shape.
    model_config = ConfigDict(extra="ignore")


class EmbeddingUsage(_VendorModel):
    """Token usage as reported by the embeddings endpoint (if at all)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class EmbeddingDataItem(_VendorModel):
    """One vector in the ``data`` array (ordered by ``index``)."""

    index: int = 0
    embedding: list[float]


class EmbeddingResponse(_VendorModel):
    """Validated ``POST /v1/embeddings`` response body."""

    data: list[EmbeddingDataItem]
    usage: EmbeddingUsage | None = None
