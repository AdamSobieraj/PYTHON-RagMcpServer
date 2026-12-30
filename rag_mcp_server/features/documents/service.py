"""Feature: S3 markdown document retrieval (thin service layer).

Talks to object storage exclusively through the ``S3DocumentService`` port;
the concrete adapter is selected in the composition root (``bootstrap``).
"""

from __future__ import annotations

from rag_mcp_server.bootstrap import get_s3_document_service
from rag_mcp_server.domain.errors import ValidationError
from rag_mcp_server.domain.s3 import ResolvedS3Object, S3TextObject, parse_s3_uri
from rag_mcp_server.ports.documents import S3DocumentService


def _format_document_result(
    *,
    resolved_object: ResolvedS3Object,
    text_object: S3TextObject,
    requested_range: str | None = None,
) -> str:
    lines = [
        f"Source (file): s3://{resolved_object.bucket_name}/{resolved_object.object_key}",
        f"Bucket: {resolved_object.bucket_name}",
        f"Object key: {resolved_object.object_key}",
    ]

    if requested_range:
        lines.append(f"Requested range: {requested_range}")
    if text_object.content_range:
        lines.append(f"S3 content range: {text_object.content_range}")
    if text_object.content_length is not None:
        lines.append(f"Returned bytes: {text_object.content_length}")
    if text_object.etag:
        lines.append(f"ETag: {text_object.etag}")

    lines.append("Content:")
    lines.append(text_object.text.rstrip())
    return "\n".join(lines)


def fetch_markdown_document(
    *,
    s3_uri: str,
    s3_service: S3DocumentService | None = None,
) -> str:
    resolved_object = parse_s3_uri(s3_uri)
    service = s3_service or get_s3_document_service()
    text_object = service.download_text_response(
        resolved_object.bucket_name,
        resolved_object.object_key,
    )
    return _format_document_result(
        resolved_object=resolved_object,
        text_object=text_object,
    )


def fetch_markdown_document_range(
    *,
    start_byte: int,
    end_byte: int | None = None,
    s3_uri: str,
    s3_service: S3DocumentService | None = None,
) -> str:
    if start_byte < 0:
        raise ValidationError("start_byte must be zero or greater.")
    if end_byte is not None and end_byte < start_byte:
        raise ValidationError("end_byte must be greater than or equal to start_byte.")

    resolved_object = parse_s3_uri(s3_uri)
    service = s3_service or get_s3_document_service()
    text_object = service.download_text_range(
        resolved_object.bucket_name,
        resolved_object.object_key,
        start_byte,
        end_byte,
    )

    requested_range = f"bytes={start_byte}-" if end_byte is None else f"bytes={start_byte}-{end_byte}"
    return _format_document_result(
        resolved_object=resolved_object,
        text_object=text_object,
        requested_range=requested_range,
    )
