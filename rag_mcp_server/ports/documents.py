"""Port: S3-compatible document service.

Structural contract for object-storage access (implemented by
adapters/s3). Features depend on this protocol, never on the adapter —
pass a fake in tests.
"""

from typing import Protocol

from rag_mcp_server.domain.s3 import S3TextObject


class S3DocumentService(Protocol):
    """Document access over S3-compatible object storage."""

    def download_text(self, bucket_name: str, object_key: str) -> str:
        """Download the object and decode it as text."""
        ...

    def download_text_response(
        self,
        bucket_name: str,
        object_key: str,
    ) -> S3TextObject:
        """Download the object with response metadata (length, etag)."""
        ...

    def download_text_range(
        self,
        bucket_name: str,
        object_key: str,
        start_byte: int,
        end_byte: int | None = None,
    ) -> S3TextObject:
        """Download a byte range of the object."""
        ...
