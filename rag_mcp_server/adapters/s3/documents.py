"""Adapter: S3-compatible object storage (boto3).

CLAUDE.md boundary rules applied here:

- all configuration is passed explicitly by the caller (the composition
  layer reads it from the validated settings -- this adapter never reads
  the environment itself);
- vendor exceptions (botocore/boto3) are translated into domain errors
  at this boundary -- callers only ever see ``DomainError`` subclasses.
"""

import os
from pathlib import Path
from typing import Generator

import boto3
import structlog
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    ReadTimeoutError,
)

from rag_mcp_server.domain.errors import (
    DomainError,
    NotFoundError,
    TransientError,
    UnauthorizedError,
    ValidationError,
)
from rag_mcp_server.domain.s3 import S3TextObject

logger = structlog.get_logger()

# S3 error codes mapped to domain errors.
_NOT_FOUND_CODES = frozenset({"NoSuchKey", "NoSuchBucket", "InvalidObjectState"})
_UNAUTHORIZED_CODES = frozenset({"AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch", "ExpiredToken"})
_TRANSIENT_CODES = frozenset({"SlowDown", "RequestTimeout", "ServiceUnavailable", "InternalError"})


def _translate_s3_error(exc: Exception) -> DomainError:
    """Translate a boto3/botocore exception into a domain error.

    ``ClientError`` is mapped by its service error code; network-level
    failures (timeouts, refused connections) are transient and retryable.
    """
    if isinstance(exc, ClientError):
        code = str(exc.response.get("Error", {}).get("Code", ""))
        detail = f"S3 ({code or 'unknown error'})"
        if code in _NOT_FOUND_CODES:
            return NotFoundError(detail)
        if code in _UNAUTHORIZED_CODES:
            return UnauthorizedError(detail)
        if code in _TRANSIENT_CODES:
            return TransientError(detail)
        return ValidationError(detail)

    if isinstance(exc, (ConnectTimeoutError, ReadTimeoutError, BotoCoreError)):
        return TransientError(f"Problem z połączeniem z S3: {exc}")

    return DomainError(f"S3: {exc}")


class DataLoaderS3Service:
    """S3-compatible object storage client.

    All configuration is passed explicitly by the caller (the composition
    layer reads it from the validated settings -- this adapter never reads
    the environment itself).
    """

    def __init__(
        self,
        *,
        aws_key: str | None = None,
        aws_secret: str | None = None,
        region: str = "eu-north-1",
        endpoint: str | None = None,
        ssl_verify: bool | None = None,
        ca_bundle: str | None = None,
    ) -> None:
        self.aws_key = aws_key
        self.aws_secret = aws_secret
        self.aws_region = region
        self.s3_endpoint = endpoint
        self.s3_verify = self._resolve_s3_verify(ssl_verify, ca_bundle)

        if not self.aws_key or not self.aws_secret:
            raise UnauthorizedError("Brak danych uwierzytelniających S3 (ustaw S3_AKID / S3_SK)")

        self.session = boto3.Session(
            aws_access_key_id=self.aws_key,
            aws_secret_access_key=self.aws_secret,
            region_name=self.aws_region,
        )

        logger.info(
            "Inicjalizacja S3Service",
            endpoint=self.s3_endpoint or "<aws-default>",
            verify=str(self.s3_verify),
        )
        if self.s3_endpoint:
            self.s3_client = self.session.client("s3", verify=self.s3_verify, endpoint_url=self.s3_endpoint)
        else:
            self.s3_client = self.session.client("s3", verify=self.s3_verify)

    @staticmethod
    def _resolve_s3_verify(ssl_verify: bool | None, ca_bundle: str | None) -> bool | str:
        """Resolve the TLS verify setting for the boto3 client.

        Precedence: explicit ssl_verify flag > explicit CA bundle path >
        a project-root CA certificate (root-ca.pem, ...) > full verification.
        """
        if ssl_verify is not None:
            return ssl_verify

        if ca_bundle:
            return DataLoaderS3Service._resolve_ca_path(ca_bundle)

        # adapters/s3/ -> rag_mcp_server/ -> project root
        project_root = Path(__file__).resolve().parents[3]
        fallback_candidates = (
            "root-ca.pem",
            "root-ca.crt",
            "ca.pem",
            "ca.crt",
        )
        for candidate in fallback_candidates:
            candidate_path = project_root / candidate
            if candidate_path.is_file():
                return str(candidate_path)

        return True

    @staticmethod
    def _resolve_ca_path(path_value: str) -> str:
        normalized = os.path.expandvars(os.path.expanduser(path_value))
        if os.path.isabs(normalized):
            return normalized

        cwd_candidate = os.path.abspath(normalized)
        if os.path.exists(cwd_candidate):
            return cwd_candidate

        # adapters/s3/ -> rag_mcp_server/ -> project root
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        project_candidate = os.path.join(project_root, normalized)
        if os.path.exists(project_candidate):
            return project_candidate

        return normalized

    def list_objects(self, bucket_name: str, prefix: str = "") -> Generator[str, None, None]:
        """
        Returns file keys only from the given prefix (folder).
        Only yields pre-converted .md files saved by Project 1.
        Skips _metadata.json files - those are loaded separately per .md file.
        """
        paginator = self.s3_client.get_paginator("list_objects_v2")

        # If prefix is empty, use empty string
        prefix_arg = prefix if prefix else ""

        # Key moment: the Prefix parameter filters files on the AWS side
        # Thanks to this, we don't fetch the list of the entire bucket
        try:
            for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix_arg):
                if "Contents" not in page:
                    continue

                for obj in page["Contents"]:
                    key = obj["Key"]

                    # Ignore the folder itself (if AWS returns it as an object)
                    if key.endswith("/"):
                        continue

                    # Skip metadata JSON files - loaded separately by the loader
                    if key.lower().endswith("_metadata.json"):
                        continue

                    # Only yield pre-converted markdown files from Project 1
                    if key.lower().endswith(".md"):
                        yield key

        except Exception as e:
            logger.error("Błąd listowania obiektów S3", error=str(e))
            raise _translate_s3_error(e) from e

    def _decode_text(self, data: bytes, *, allow_replacement: bool = False) -> str:
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            if allow_replacement:
                return data.decode("utf-8", errors="replace")

            return data.decode("windows-1252")

    @staticmethod
    def _normalize_etag(etag: str | None) -> str | None:
        if not etag:
            return None
        return etag.strip('"')

    def download_text_response(
        self,
        bucket_name: str,
        object_key: str,
    ) -> S3TextObject:
        try:
            response = self.s3_client.get_object(Bucket=bucket_name, Key=object_key)
            data = response["Body"].read()
            return S3TextObject(
                text=self._decode_text(data),
                content_length=response.get("ContentLength"),
                etag=self._normalize_etag(response.get("ETag")),
            )
        except Exception as e:
            logger.error("Błąd pobierania obiektu S3", object_key=object_key, error=str(e))
            raise _translate_s3_error(e) from e

    def download_text(self, bucket_name: str, object_key: str) -> str:
        return self.download_text_response(bucket_name, object_key).text

    def download_text_range(
        self,
        bucket_name: str,
        object_key: str,
        start_byte: int,
        end_byte: int | None = None,
    ) -> S3TextObject:
        if start_byte < 0:
            raise ValidationError("start_byte must be zero or greater.")
        if end_byte is not None and end_byte < start_byte:
            raise ValidationError("end_byte must be greater than or equal to start_byte.")

        range_header = f"bytes={start_byte}-" if end_byte is None else f"bytes={start_byte}-{end_byte}"

        try:
            response = self.s3_client.get_object(
                Bucket=bucket_name,
                Key=object_key,
                Range=range_header,
            )
            data = response["Body"].read()
            return S3TextObject(
                text=self._decode_text(data, allow_replacement=True),
                content_length=response.get("ContentLength"),
                content_range=response.get("ContentRange"),
                etag=self._normalize_etag(response.get("ETag")),
            )
        except Exception as e:
            logger.error(
                "Błąd pobierania zakresu obiektu S3",
                object_key=object_key,
                range_header=range_header,
                error=str(e),
            )
            raise _translate_s3_error(e) from e

    def download_bytes(self, bucket_name: str, key: str) -> bytes:
        try:
            response = self.s3_client.get_object(Bucket=bucket_name, Key=key)
            body: bytes = response["Body"].read()
            return body
        except Exception as e:
            logger.error("Błąd pobierania bajtów S3", error=str(e))
            raise _translate_s3_error(e) from e

    def upload_bytes(
        self,
        bucket_name: str,
        key: str,
        data: bytes,
        content_type: str | None = None,
    ) -> None:
        """
        Uploads bytes to S3.

        Args:
            bucket_name: S3 bucket name
            key: File key (path) in S3
            data: Data in bytes format
            content_type: MIME type (default 'application/octet-stream')
        """
        try:
            put_kwargs: dict[str, object] = {
                "Bucket": bucket_name,
                "Key": key,
                "Body": data,
            }
            if content_type:
                put_kwargs["ContentType"] = content_type

            self.s3_client.put_object(**put_kwargs)
        except Exception as e:
            logger.error("Błąd zapisu do S3", key=key, error=str(e))
            raise _translate_s3_error(e) from e
