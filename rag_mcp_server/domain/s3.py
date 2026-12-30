"""Domain: S3 object addressing and value objects (pure logic)."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from rag_mcp_server.domain.errors import ValidationError


@dataclass(frozen=True, slots=True)
class ResolvedS3Object:
    bucket_name: str
    object_key: str


@dataclass(frozen=True, slots=True)
class S3TextObject:
    text: str
    content_length: int | None = None
    content_range: str | None = None
    etag: str | None = None


def parse_s3_uri(s3_uri: str) -> ResolvedS3Object:
    normalized_uri = s3_uri.strip()
    if not normalized_uri:
        raise ValidationError("s3_uri must be a non-empty string.")

    parsed = urlparse(normalized_uri)
    if parsed.scheme.lower() != "s3":
        raise ValidationError("s3_uri must use the s3:// scheme.")
    if not parsed.netloc:
        raise ValidationError("s3_uri must include a bucket name.")

    object_key = parsed.path.lstrip("/")
    if not object_key:
        raise ValidationError("s3_uri must include an object key.")

    return ResolvedS3Object(
        bucket_name=parsed.netloc,
        object_key=object_key,
    )
