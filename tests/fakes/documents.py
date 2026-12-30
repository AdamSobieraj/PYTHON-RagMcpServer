"""Fake for the S3DocumentService port (object storage).

Set ``text_object`` for full downloads and ``range_text_object`` for byte-range
downloads before calling the feature; an unconfigured call path raises, so a
wrong call fails the test loudly instead of returning None.
"""

from rag_mcp_server.domain.s3 import S3TextObject


class FakeS3Service:
    def __init__(self) -> None:
        self.bucket_name: str | None = None
        self.object_key: str | None = None
        self.start_byte: int | None = None
        self.end_byte: int | None = None
        self.text_object: S3TextObject | None = None
        self.range_text_object: S3TextObject | None = None

    def download_text(self, bucket_name: str, object_key: str) -> str:
        self.bucket_name = bucket_name
        self.object_key = object_key
        if self.text_object is None:
            raise NotImplementedError("FakeS3Service: set text_object first")
        return self.text_object.text

    def download_text_response(self, bucket_name: str, object_key: str) -> S3TextObject:
        self.bucket_name = bucket_name
        self.object_key = object_key
        if self.text_object is None:
            raise NotImplementedError("FakeS3Service: set text_object first")
        return self.text_object

    def download_text_range(
        self,
        bucket_name: str,
        object_key: str,
        start_byte: int,
        end_byte: int | None = None,
    ) -> S3TextObject:
        self.bucket_name = bucket_name
        self.object_key = object_key
        self.start_byte = start_byte
        self.end_byte = end_byte
        if self.range_text_object is None:
            raise NotImplementedError("FakeS3Service: set range_text_object first")
        return self.range_text_object
